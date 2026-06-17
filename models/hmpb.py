"""Hybrid spatial-spectral message passing block used by DFDM."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric import nn as pygnn
from torch_geometric.nn import ChebConv
from torch_geometric.utils import dense_to_sparse

Linear_pyg = nn.Linear

class DynamicFusionLayer(nn.Module):
    def __init__(self, dim_h, config):
        super().__init__()
        self.dim_h = dim_h
        self.config = config
        self.strategy = config.fusion.strategy

        if self.strategy == "sigmoid":
            gamma_init = getattr(config.fusion, 'sigmoid_gamma_init', 1.0)
            delta_init = getattr(config.fusion, 'sigmoid_delta_init', 0.0)
            self.gamma = nn.Parameter(torch.tensor(gamma_init, dtype=torch.float32))
            self.delta = nn.Parameter(torch.tensor(delta_init, dtype=torch.float32))
            self.sigmoid = nn.Sigmoid()
        elif self.strategy == "fixed":
            self.fixed_ws = config.fusion.fixed_ws
            self.fixed_wf = 1.0 - self.fixed_ws
        elif self.strategy == "linear":
            self.linear_a = config.fusion.linear_a
            self.linear_b = config.fusion.linear_b
        elif self.strategy == "none":
            pass
        else:
            raise ValueError(f"Unsupported fusion strategy: {self.strategy}")

    def forward(self, x_s, x_f, log_snr_value, batch_size, num_nodes):
        device = x_s.device
        if self.strategy == "sigmoid":
            log_snr_expanded = log_snr_value.unsqueeze(1).repeat(1, num_nodes).reshape(-1, 1)
            w_s = self.sigmoid(self.gamma * log_snr_expanded + self.delta)
            w_f = 1 - w_s
        elif self.strategy == "fixed":
            w_s = torch.ones((batch_size * num_nodes, 1), device=device) * self.fixed_ws
            w_f = 1-w_s
  
        elif self.strategy == "linear":
            log_snr_expanded = log_snr_value.unsqueeze(1).repeat(1, num_nodes).reshape(-1, 1)
            w_s = self.linear_a * log_snr_expanded + self.linear_b
            w_s = torch.clamp(w_s, 0.0, 1.0)
            w_f = 1 - w_s
        elif self.strategy == "none":
            w_s = torch.ones((batch_size * num_nodes, 1), device=device) * 0.5
            w_f = torch.ones_like(w_s) * 0.5
            x_fusion = (x_s + x_f) / 2.0
            w_s_mean = w_s.reshape(batch_size, num_nodes).mean(dim=1)
            w_f_mean = w_f.reshape(batch_size, num_nodes).mean(dim=1)
            return x_fusion, w_s_mean, w_f_mean

        x_fusion = w_s * x_s + w_f * x_f
        w_s_mean = w_s.reshape(batch_size, num_nodes).mean(dim=1)
        w_f_mean = w_f.reshape(batch_size, num_nodes).mean(dim=1)
        
        return x_fusion, w_s_mean, w_f_mean

class HybridMPBlock(nn.Module):
    def __init__(self, dim_h,
                 local_gnn_type, global_model_type, num_heads,
                 config, sde=None, temb_dim=None, act=None, dropout=0.0, attn_dropout=0.0,
                 cheb_k=3, normalization='sym'):
        super().__init__()

        self.dim_h = dim_h
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.local_gnn_type = local_gnn_type
        self.global_model_type = global_model_type
        self.cheb_k = cheb_k
        self.normalization = normalization
        self.sde = sde
        self.dropout = nn.Dropout(dropout)
        self.config = config
        self.act = act if act is not None else nn.ReLU()
        self.step = 0

        if temb_dim is not None:
            self.t_node = nn.Sequential(
                nn.Linear(temb_dim, dim_h),
                nn.LayerNorm(dim_h)
            )
            self.t_edge = nn.Sequential(
                nn.Linear(temb_dim, dim_h),
                nn.LayerNorm(dim_h)
            )
        else:
            self.t_node = None
            self.t_edge = None

        if local_gnn_type == 'GINE' or local_gnn_type == 'GIN':
            self.local_model = pygnn.GINEConv(
                nn.Sequential(
                    nn.Linear(dim_h, dim_h),
                    nn.LayerNorm(dim_h),
                    self.act
                ),
                edge_dim=dim_h
            )
        elif local_gnn_type == 'GAT':
            self.local_model = pygnn.GATConv(
                dim_h, dim_h // num_heads,
                heads=num_heads, dropout=attn_dropout, edge_dim=dim_h
            )
        elif local_gnn_type == 'None' or local_gnn_type is None:
            self.local_model = None
        else:
            raise ValueError(f"Unsupported local GNN type: {local_gnn_type}")

        if global_model_type == 'ChebConv':
            self.cheb_conv = ChebConv(
                in_channels=dim_h,
                out_channels=dim_h,
                K=cheb_k,
                normalization=normalization,
                bias=True
            )
            self.edge_feat_net = nn.Sequential(
                nn.Linear(dim_h, dim_h),
                nn.LayerNorm(dim_h),
                self.act,
                nn.Linear(dim_h, dim_h),
                nn.LayerNorm(dim_h),
                self.act,
                nn.Linear(dim_h, 1),
                nn.Sigmoid()
            )
            self.cheb_norm = nn.LayerNorm(dim_h)
        else:
            raise ValueError(f"Unsupported spectral model type: {global_model_type}")

        self.ff_linear1 = nn.Sequential(
            nn.Linear(dim_h, dim_h * 2),
            nn.LayerNorm(dim_h * 2)
        )
        self.ff_linear2 = nn.Sequential(
            nn.Linear(dim_h * 2, dim_h),
            nn.LayerNorm(dim_h)
        )
        self.norm2_node = nn.LayerNorm(dim_h)

        self.ff_linear3 = nn.Sequential(
            nn.Linear(dim_h, dim_h * 2),
            nn.LayerNorm(dim_h * 2)
        )
        self.ff_linear4 = nn.Sequential(
            nn.Linear(dim_h * 2, dim_h),
            nn.LayerNorm(dim_h)
        )
        self.norm2_edge = nn.LayerNorm(dim_h)
        
        self.grad_clip_value = 1.0

        self.dynamic_fusion = DynamicFusionLayer(dim_h, config)

    def _ff_block_node(self, x):
        x = self.dropout(self.act(self.ff_linear1(x)))
        return self.dropout(self.ff_linear2(x))

    def _ff_block_edge(self, x):
        x = self.dropout(self.act(self.ff_linear3(x)))
        return self.dropout(self.ff_linear4(x))
    
    def _prepare_cheb_input(self, h, dense_edge, adj_mask, batch_size, num_nodes):
        adj = torch.ones(
            (batch_size, num_nodes, num_nodes),
            device=h.device,
            dtype=torch.float
        ) * adj_mask.squeeze(-1).float()
        
        if dense_edge is not None:
            dense_edge_reshaped = dense_edge.reshape(-1, self.dim_h)
            edge_weights = self.edge_feat_net(dense_edge_reshaped)
            edge_weights = edge_weights.reshape(batch_size, num_nodes, num_nodes, 1).squeeze(-1)
            edge_weights = 0.5 * (edge_weights + edge_weights.transpose(1, 2))
            edge_weights = edge_weights * adj_mask.squeeze(-1).float()
            adj = edge_weights
        
        batch_index = torch.arange(batch_size, device=h.device).repeat_interleave(num_nodes)
        
        edge_indices = []
        edge_attrs = []
        for i in range(batch_size):
            edge_index_i, edge_attr_i = dense_to_sparse(adj[i])
            offset = i * num_nodes
            edge_index_i = edge_index_i + offset
            edge_indices.append(edge_index_i)
            edge_attrs.append(edge_attr_i)
        
        if not edge_indices:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=h.device)
            edge_attr = torch.empty((0,), dtype=torch.float, device=h.device)
        else:
            edge_index = torch.cat(edge_indices, dim=1)
            edge_attr = torch.cat(edge_attrs, dim=0)
        
        return h, edge_index, edge_attr, batch_index

    def forward(self, h, edge_index, dense_edge, dense_index, node_mask, adj_mask, temb=None, t=None):
        B = node_mask.shape[0]
        N = node_mask.shape[1]
        device = h.device
        h_in1 = h.clone()
        h_in2 = dense_edge.clone()

        w_s_mean = torch.ones(B, device=device) * 0.5
        w_f_mean = torch.ones(B, device=device) * 0.5
        log_snr_mean = 0.0

        if temb is not None and self.t_node is not None:
            temb_clone = temb.detach().clone()
            t_edge_output = self.t_edge(self.act(temb_clone))
            dense_edge = (dense_edge + t_edge_output[:, None, None, :]) * adj_mask
            t_node_output = self.t_node(self.act(temb_clone))
            t_node_expanded = t_node_output.unsqueeze(1).repeat(1, N, 1).reshape(-1, self.dim_h)
            h = (h + t_node_expanded) * node_mask.reshape(-1, 1)
        else:
            h = h * node_mask.reshape(-1, 1)
            dense_edge = dense_edge * adj_mask

        h_out_list = []

        if self.local_model is not None:
            if len(dense_index) > 0:
                edge_attr = dense_edge[dense_index].detach().clone()
            else:
                edge_attr = torch.zeros((edge_index.shape[1], self.dim_h), device=device)
            
            h_local = self.local_model(h, edge_index, edge_attr)
            h_local = h_local * node_mask.reshape(-1, 1)
            h_local = h_in1 + self.dropout(h_local)
            h_local = self.act(self.norm2_node(h_local))
            h_out_list.append(h_local)
        
        if self.cheb_conv is not None:
            h_flat, edge_index_full, edge_attr_full, batch_index = self._prepare_cheb_input(
                h, dense_edge, adj_mask, B, N
            )
            h_cheb = self.cheb_conv(
                x=h_flat,
                edge_index=edge_index_full,
                edge_weight=edge_attr_full
            )
            h_cheb = self.cheb_norm(h_cheb)
            h_cheb = h_in1 + self.dropout(h_cheb)
            h_cheb = self.act(self.norm2_node(h_cheb))
            h_cheb = h_cheb * node_mask.reshape(-1, 1)
            h_out_list.append(h_cheb)
        
        if len(h_out_list) == 2 and self.dynamic_fusion is not None and t is not None and self.sde is not None:
            log_snr_value, _, _ = self.sde.log_snr(t)
            log_snr_mean = log_snr_value.mean().item()
            
            h_local, h_cheb = h_out_list
            h, w_s_mean, w_f_mean = self.dynamic_fusion(
                x_s=h_local, x_f=h_cheb, log_snr_value=log_snr_value,
                batch_size=B, num_nodes=N
            )
            h = h * node_mask.reshape(-1, 1)
        elif len(h_out_list) > 0:
            h = sum(h_out_list) * node_mask.reshape(-1, 1)
        else:
            h = h * node_mask.reshape(-1, 1)

        h = h + self._ff_block_node(h)
        h = self.norm2_node(h) * node_mask.reshape(-1, 1)

        h_dense = h.view(B, N, -1)
        dense_edge = (h_dense.unsqueeze(1) + h_dense.unsqueeze(2)) + dense_edge
        dense_edge = dense_edge * adj_mask

        dense_edge_reshaped = dense_edge.reshape(-1, self.dim_h)
        dense_edge_ff = self._ff_block_edge(dense_edge_reshaped)
        dense_edge = dense_edge + dense_edge_ff.reshape(B, N, N, self.dim_h)
        dense_edge = self.norm2_edge(dense_edge) * adj_mask

        h = torch.nan_to_num(h, nan=0.0, posinf=1e5, neginf=-1e5)
        h = h * node_mask.reshape(-1, 1)
        dense_edge = torch.nan_to_num(dense_edge, nan=0.0, posinf=1e5, neginf=-1e5)
        dense_edge = dense_edge * adj_mask

        self.step += 1

        return h, dense_edge, w_s_mean, w_f_mean, log_snr_mean