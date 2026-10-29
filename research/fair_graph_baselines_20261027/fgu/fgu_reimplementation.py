"""Transparent research reimplementation of FGU (arXiv:2505.09702v1).

NOT author code, NOT a claim of exact numerical reproduction or certified deletion.
Main equations: local DP (4), global DP (5), global CE+alpha*DP (6),
local CE+alpha_local*DP+beta_local*global (7), alternating updates (10).
See IMPLEMENTATION_NOTES.md for the paper's aggregation/reset ambiguities.
Only torch/numpy are required. The core does not load datasets or select on TEST.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
from typing import Callable, Iterable
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call


@dataclass
class GraphData:
    x: torch.Tensor
    y: torch.Tensor
    s: torch.Tensor
    edge_index: torch.Tensor
    train_mask: torch.Tensor
    node_ids: torch.Tensor | None = None
    adj: torch.Tensor | None = None

    def __post_init__(self):
        n = self.x.shape[0]
        dev = self.x.device
        if self.node_ids is None:
            self.node_ids = torch.arange(n, device=dev)
        self.y = self.y.to(dev).long().reshape(-1)
        self.s = self.s.to(dev).long().reshape(-1)
        self.edge_index = self.edge_index.to(dev).long()
        self.train_mask = self.train_mask.to(dev).bool().reshape(-1)
        self.node_ids = self.node_ids.to(dev).long().reshape(-1)
        assert self.y.numel() == self.s.numel() == self.train_mask.numel() == self.node_ids.numel() == n
        assert len(torch.unique(self.node_ids)) == n
        assert self.edge_index.ndim == 2 and self.edge_index.shape[0] == 2
        if self.edge_index.numel():
            assert int(self.edge_index.min()) >= 0 and int(self.edge_index.max()) < n
        assert set(self.y[self.train_mask].detach().cpu().tolist()).issubset({0, 1})
        assert set(self.s[self.train_mask].detach().cpu().tolist()).issubset({0, 1})
        if self.adj is None:
            self.adj = normalized_adjacency(n, self.edge_index, self.x.dtype)

    def to(self, device):
        return GraphData(self.x.to(device), self.y.to(device), self.s.to(device),
                         self.edge_index.to(device), self.train_mask.to(device),
                         self.node_ids.to(device), self.adj.to(device))


def normalized_adjacency(n: int, edges: torch.Tensor, dtype=torch.float32):
    """Symmetric D^-1/2(A+I)D^-1/2. Binary edges; self-loops added once."""
    dev = edges.device
    off = edges[:, edges[0] != edges[1]]
    ids = torch.arange(n, device=dev)
    edges = torch.cat([off, torch.stack([ids, ids])], dim=1)
    raw = torch.sparse_coo_tensor(edges, torch.ones(edges.shape[1], device=dev, dtype=dtype),
                                  (n, n)).coalesce()
    ind = raw.indices()
    vals = torch.ones(ind.shape[1], device=dev, dtype=dtype)
    deg = torch.zeros(n, device=dev, dtype=dtype).scatter_add_(0, ind[0], vals)
    vals = deg[ind[0]].clamp_min(1).rsqrt() * deg[ind[1]].clamp_min(1).rsqrt()
    return torch.sparse_coo_tensor(ind, vals, (n, n)).coalesce()


def induced_subgraph(data: GraphData, keep: torch.Tensor | Iterable[int]):
    keep = torch.as_tensor(keep, device=data.x.device)
    if keep.dtype == torch.bool:
        keep = torch.nonzero(keep, as_tuple=False).flatten()
    keep = keep.long()
    assert len(keep) > 0, 'Empty shard; use fewer shards or another fixed partition.'
    remap = torch.full((data.x.shape[0],), -1, device=data.x.device, dtype=torch.long)
    remap[keep] = torch.arange(len(keep), device=data.x.device)
    mapped = remap[data.edge_index]
    mapped = mapped[:, (mapped >= 0).all(dim=0)]
    return GraphData(data.x[keep], data.y[keep], data.s[keep], mapped,
                     data.train_mask[keep], data.node_ids[keep])


def remove_nodes(data: GraphData, forgotten_global_ids: Iterable[int]):
    forgotten = torch.as_tensor(list(forgotten_global_ids), device=data.x.device, dtype=torch.long)
    assert torch.isin(forgotten, data.node_ids).all(), 'Deletion IDs are not present in input.'
    return induced_subgraph(data, ~torch.isin(data.node_ids, forgotten))


def balanced_affinity_partition(data: GraphData, shards: int, seed: int,
                                iterations: int = 15, capacity_slack: float = .05):
    """Our sparse balanced label-affinity heuristic, NOT GraphEraser author BLPA.

    Uses topology only. No labels, groups or TEST results enter partitioning.
    Caller may instead supply a separately verified GraphEraser assignment.
    """
    n = len(data.x)
    if not 1 <= shards <= n:
        raise ValueError('shards must be between 1 and number of nodes')
    rng = np.random.default_rng(seed)
    assignment = np.empty(n, dtype=np.int64)
    for k, nodes in enumerate(np.array_split(rng.permutation(n), shards)):
        assignment[nodes] = k
    src, dst = data.edge_index.detach().cpu().numpy()
    capacity = int(np.ceil(n / shards * (1 + capacity_slack)))
    for _ in range(iterations):
        counts = np.zeros((n, shards), dtype=np.int32)
        np.add.at(counts, (dst, assignment[src]), 1)
        sizes = np.bincount(assignment, minlength=shards)
        moves = 0
        for node in rng.permutation(n):
            old = assignment[node]
            scores = counts[node].astype(np.float64)
            # Strict affinity improvement prevents arbitrary moves for isolated nodes.
            feasible = (sizes < capacity) & (scores > scores[old])
            if not feasible.any() or sizes[old] <= 1:
                continue
            best = np.flatnonzero(feasible & (scores == scores[feasible].max()))
            new = int(rng.choice(best))
            assignment[node] = new
            sizes[old] -= 1
            sizes[new] += 1
            moves += 1
        if moves == 0:
            break
    assert np.bincount(assignment, minlength=shards).max() <= capacity
    return torch.as_tensor(assignment, device=data.x.device)


class BinaryGCN(nn.Module):
    def __init__(self, features: int, hidden: int = 64, dropout: float = .5):
        super().__init__()
        self.lin1 = nn.Linear(features, hidden)
        self.lin2 = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, data: GraphData):
        h = self.lin1(torch.sparse.mm(data.adj, data.x))
        h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
        return self.lin2(torch.sparse.mm(data.adj, h)).squeeze(-1)


@dataclass
class FGUConfig:
    shards: int = 20
    hidden: int = 64
    dropout: float = .5
    epochs_original: int = 500
    epochs_aggregation: int = 100
    epochs_unlearn: int = 500
    learning_rate: float = .001
    lambda_learning_rate: float = .001
    weight_decay: float = .001
    alpha_global: float = .5
    alpha_local: float = .5
    beta_local: float = 1.
    alignment_period: int = 10
    aggregation_mode: str = 'parameter'
    lambda_constraint: str = 'softmax'
    reset_rule: str = 'affected'
    update_rule: str = 'all'
    reset_lambda: bool = True
    partition_iterations: int = 15
    partition_slack: float = .05
    log_every: int = 25
    device: str = 'cpu'


def soft_dp(prob: torch.Tensor, sensitive: torch.Tensor, mask: torch.Tensor):
    a, b = mask & (sensitive == 0), mask & (sensitive == 1)
    if not bool(a.any() and b.any()):
        # Undefined local group difference: explicitly skip it, retain CE/global loss.
        return prob.sum() * 0.
    return (prob[a].mean() - prob[b].mean()).abs()


def simplex_projection(v: torch.Tensor):
    u, _ = torch.sort(v, descending=True)
    css = u.cumsum(0) - 1
    ids = torch.arange(1, len(u) + 1, device=v.device)
    valid = u - css / ids > 0
    rho = int(valid.nonzero()[-1])
    return (v - css[rho] / (rho + 1)).clamp_min(0)


class FGUReimplementation:
    method_name = 'FGU-reimplementation'
    source = 'https://arxiv.org/html/2505.09702v1'

    def __init__(self, config: FGUConfig | None = None, seed: int = 0,
                 model_factory: Callable[[int], nn.Module] | None = None):
        self.config = config or FGUConfig()
        self.seed = seed
        self.model_factory = model_factory
        c = self.config
        if c.aggregation_mode not in {'parameter', 'posterior'}:
            raise ValueError('unknown aggregation mode')
        if c.lambda_constraint not in {'softmax', 'simplex'}:
            raise ValueError('unknown lambda constraint')
        if c.reset_rule not in {'affected', 'all', 'none'} or c.update_rule not in {'all', 'affected'}:
            raise ValueError('unknown reset/update rule')
        if c.alignment_period < 1:
            raise ValueError('alignment period must be >=1')
        self.history = []
        self.models = []
        self.assignment_by_id = {}
        self.initial_state = None
        self.lambda_parameter = None
        self.features = None

    def _new_model(self):
        if self.model_factory:
            return self.model_factory(self.features).to(self.config.device)
        return BinaryGCN(self.features, self.config.hidden, self.config.dropout).to(self.config.device)

    def weights(self):
        if self.config.lambda_constraint == 'softmax':
            return self.lambda_parameter.softmax(dim=0)
        return self.lambda_parameter

    def _reset_lambda(self):
        v = torch.zeros(self.config.shards, device=self.config.device)
        if self.config.lambda_constraint == 'simplex':
            v.fill_(1 / self.config.shards)
        self.lambda_parameter = nn.Parameter(v)

    def _posterior(self, graph, mode=None, detach_models=False, detach_lambda=False):
        mode = mode or self.config.aggregation_mode
        weights = self.weights().detach() if detach_lambda else self.weights()
        if mode == 'parameter':
            params = {}
            named = [dict(m.named_parameters()) for m in self.models]
            for name in named[0]:
                pp = [p[name].detach() if detach_models else p[name] for p in named]
                params[name] = sum(w * p for w, p in zip(weights, pp))
            logits = functional_call(self.models[0], params, (graph,))
            return logits.sigmoid()
        if mode == 'posterior':
            probs = []
            for model in self.models:
                if detach_models:
                    params = {n: p.detach() for n, p in model.named_parameters()}
                    probs.append(functional_call(model, params, (graph,)).sigmoid())
                else:
                    probs.append(model(graph).sigmoid())
            return sum(w * p for w, p in zip(weights, probs))
        raise ValueError(mode)

    def _global_loss(self, graph, detach_models=False, detach_lambda=False, fair=True):
        prob = self._posterior(graph, detach_models=detach_models, detach_lambda=detach_lambda)
        mask = graph.train_mask
        if not bool(mask.any()):
            raise ValueError('No retained training labels')
        ce = F.binary_cross_entropy(prob[mask].clamp(1e-7, 1 - 1e-7), graph.y[mask].to(prob.dtype))
        dp = soft_dp(prob, graph.s, mask)
        return ce + (self.config.alpha_global * dp if fair else 0), ce, dp

    def _lambda_step(self, graph, optimizer, fair=True):
        optimizer.zero_grad(set_to_none=True)
        loss, _, _ = self._global_loss(graph, detach_models=True, fair=fair)
        loss.backward()
        optimizer.step()
        if self.config.lambda_constraint == 'simplex':
            with torch.no_grad():
                self.lambda_parameter.copy_(simplex_projection(self.lambda_parameter))

    def fit_original(self, graph: GraphData, shard_assignment=None, on_epoch=None):
        """CE-train original shards, then learn CE aggregation on TRAIN only.

        Graph is not stored internally. Cache state_dict() once for all VAL candidates.
        node_ids are stable original IDs; assignment follows rows of this graph.
        """
        c = self.config
        torch.manual_seed(self.seed)
        graph = graph.to(c.device)
        self.features = graph.x.shape[1]
        template = self._new_model()
        self.initial_state = {n: t.detach().cpu().clone() for n, t in template.state_dict().items()}
        self.models = [copy.deepcopy(template) for _ in range(c.shards)]
        self._reset_lambda()
        if shard_assignment is None:
            assignment = balanced_affinity_partition(graph, c.shards, self.seed,
                         c.partition_iterations, c.partition_slack)
            self.partition_source = 'our-balanced-affinity-v1'
        else:
            assignment = torch.as_tensor(shard_assignment, device=c.device).long()
            assert len(assignment) == len(graph.x)
            assert set(assignment.cpu().tolist()) == set(range(c.shards))
            self.partition_source = 'caller-supplied-fixed-assignment'
        self.assignment_by_id = dict(zip(graph.node_ids.cpu().tolist(), assignment.cpu().tolist()))
        shard_graphs = [induced_subgraph(graph, assignment == k) for k in range(c.shards)]
        optimizers = [torch.optim.Adam(m.parameters(), lr=c.learning_rate, weight_decay=c.weight_decay)
                      for m in self.models]
        for epoch in range(c.epochs_original):
            losses = []
            for model, sg, opt in zip(self.models, shard_graphs, optimizers):
                if not bool(sg.train_mask.any()):
                    continue
                model.train();opt.zero_grad(set_to_none=True)
                logit = model(sg)
                loss = F.binary_cross_entropy_with_logits(logit[sg.train_mask], sg.y[sg.train_mask].to(logit.dtype))
                loss.backward();opt.step();losses.append(float(loss.detach()))
            if epoch % c.log_every == 0 or epoch + 1 == c.epochs_original:
                row = {'phase':'original', 'epoch':epoch+1, 'local_ce':float(np.mean(losses))}
                self.history.append(row)
                if on_epoch:on_epoch(row)
        for model in self.models:model.eval()
        opt_lambda = torch.optim.Adam([self.lambda_parameter], lr=c.lambda_learning_rate)
        for _ in range(c.epochs_aggregation):self._lambda_step(graph, opt_lambda, fair=False)
        return self

    def unlearn(self, retained_graph: GraphData, forgotten_global_ids: Iterable[int], on_epoch=None):
        """Node deletion: accept ONLY compact retained rows and remapped edges.

        Original feature/label/group tensors are not present in internal state.
        Reset affected shard parameters before fair retraining; all-shard alignment
        follows Algorithm 1 by default. This is not an exact-deletion certificate.
        """
        if not self.models:raise RuntimeError('Call fit_original or load_state_dict first')
        c = self.config
        torch.manual_seed(self.seed + 104729)
        g = retained_graph.to(c.device)
        forgotten = set(map(int, forgotten_global_ids))
        retained = set(g.node_ids.cpu().tolist())
        original = set(self.assignment_by_id)
        if not forgotten.issubset(original):raise ValueError('Unknown forgotten IDs')
        if retained != original - forgotten:
            raise ValueError('Retained IDs must equal original IDs minus forgotten IDs')
        if forgotten & retained:raise ValueError('Deleted record still present')
        assignment = torch.tensor([self.assignment_by_id[i] for i in g.node_ids.cpu().tolist()],device=c.device)
        affected = {self.assignment_by_id[i] for i in forgotten}
        resets = set(range(c.shards)) if c.reset_rule == 'all' else affected if c.reset_rule == 'affected' else set()
        for k in resets:self.models[k].load_state_dict(self.initial_state)
        if c.reset_lambda:self._reset_lambda()
        active = set(range(c.shards)) if c.update_rule == 'all' else affected
        # Fully deleted shards require a separately specified ensemble-removal policy.
        if set(assignment.cpu().tolist()) != set(range(c.shards)):
            raise ValueError('A shard became empty; no silent replacement/repartition is allowed')
        shards = [induced_subgraph(g, assignment == k) for k in range(c.shards)]
        opts = [torch.optim.Adam(m.parameters(),lr=c.learning_rate,weight_decay=c.weight_decay) for m in self.models]
        opt_lambda = torch.optim.Adam([self.lambda_parameter],lr=c.lambda_learning_rate)
        self.unlearn_metadata = {'forgotten_ids':sorted(forgotten), 'affected_shards':sorted(affected),
            'reset_shards':sorted(resets), 'updated_shards':sorted(active),
            'local_missing_group_shards':[k for k,sg in enumerate(shards) if len(torch.unique(sg.s[sg.train_mask]))<2],
            'retained_rows':len(g.x), 'retained_edges':g.edge_index.shape[1]}
        for epoch in range(c.epochs_unlearn):
            for model,opt in zip(self.models,opts):model.train();opt.zero_grad(set_to_none=True)
            local_values=[]
            for k in active:
                sg=shards[k]
                if not bool(sg.train_mask.any()):continue
                logit=self.models[k](sg)
                local_ce=F.binary_cross_entropy_with_logits(logit[sg.train_mask],sg.y[sg.train_mask].to(logit.dtype))
                local_dp=soft_dp(logit.sigmoid(),sg.s,sg.train_mask)
                local_loss=local_ce+c.alpha_local*local_dp
                local_loss.backward()
                local_values.append(float(local_loss.detach()))
            # One global term, not K copies: gradient on theta_k matches Eq(7).
            gl,ce,dp=self._global_loss(g,detach_lambda=True)
            (c.beta_local*gl).backward()
            for k in active:opts[k].step()
            # Recompute after theta update, a documented alternating-update choice.
            if epoch % c.alignment_period == 0:
                for model in self.models:model.eval()
                self._lambda_step(g,opt_lambda,fair=True)
            if epoch % c.log_every == 0 or epoch+1==c.epochs_unlearn:
                row={'phase':'unlearn','epoch':epoch+1,'local_loss':float(np.mean(local_values)) if local_values else None,
                     'global_ce':float(ce.detach()),'global_soft_dp':float(dp.detach()),
                     'weights':self.weights().detach().cpu().tolist()}
                self.history.append(row)
                if on_epoch:on_epoch(row)
        for model in self.models:model.eval()
        return self

    def predict_proba(self, graph: GraphData, mode: str | None = None):
        for model in self.models:model.eval()
        with torch.no_grad():return self._posterior(graph.to(self.config.device),mode=mode).detach()

    def state_dict(self):
        return {'method':self.method_name,'source':self.source,'config':asdict(self.config),'seed':self.seed,
                'features':self.features,'initial_state':copy.deepcopy(self.initial_state),
                'models':[{n:t.detach().cpu().clone() for n,t in m.state_dict().items()} for m in self.models],
                'lambda_parameter':self.lambda_parameter.detach().cpu().clone(),
                'assignment_by_id':copy.deepcopy(self.assignment_by_id),
                'partition_source':getattr(self,'partition_source',None),'history':copy.deepcopy(self.history),
                'unlearn_metadata':copy.deepcopy(getattr(self,'unlearn_metadata',None))}

    def load_state_dict(self, state):
        """Load original cache while retaining this instance's candidate config/device."""
        if state['method']!=self.method_name:raise ValueError('Not an FGU-reimplementation state')
        if len(state['models'])!=self.config.shards:raise ValueError('Shard count mismatch')
        if state['config']['lambda_constraint']!=self.config.lambda_constraint:
            raise ValueError('Original cache lambda parameterization mismatch')
        self.seed=state['seed'];self.features=state['features']
        self.initial_state=copy.deepcopy(state['initial_state'])
        self.models=[self._new_model() for _ in state['models']]
        for m,sd in zip(self.models,state['models']):m.load_state_dict(sd);m.eval()
        self.lambda_parameter=nn.Parameter(state['lambda_parameter'].to(self.config.device).clone())
        self.assignment_by_id={int(k):int(v) for k,v in state['assignment_by_id'].items()}
        self.partition_source=state.get('partition_source')
        self.history=copy.deepcopy(state['history'])
        if state.get('unlearn_metadata'):self.unlearn_metadata=copy.deepcopy(state['unlearn_metadata'])
        return self
