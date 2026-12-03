"""LSTM distribution model used by DeepAR."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import NegativeBinomial, Normal


class DeepARLSTM(nn.Module):
    def __init__(
        self, input_size, output_size, hidden_size: int, layer_num: int,
        item_num, embedding_dim, batch_first=True, bidirectional=False,
        distribution="negative-binomial",
    ):
        super().__init__()
        if not batch_first or bidirectional:
            raise ValueError("DeepAR requires batch_first=True and a unidirectional LSTM")
        if distribution not in ("negative-binomial", "normal"):
            raise ValueError("distribution must be 'negative-binomial' or 'normal'")
        self.output_size = output_size
        self.dist = distribution
        self.layer_num = layer_num
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(item_num, embedding_dim)
        self.lstm = nn.LSTM(input_size, hidden_size, layer_num, batch_first=True)
        self.linear = nn.Linear(hidden_size, 2 * output_size)

    # h、c 用于预测时传入上一步的隐藏状态和细胞状态。
    def forward(self, x, v, emb, h=None, c=None):
        if (h is None) != (c is None):
            raise ValueError("h and c must either both be provided or both be None")
        # 将 item_id 转换为 embedding，扩展到时间维度；expand 不会复制数据。
        item_emb = self.embedding(emb).unsqueeze(1).expand(-1, x.size(1), -1)
        # x 为 [batch, seq_len, feature]，在最后一维拼接 embedding。
        x = torch.cat((x, item_emb), dim=-1)
        # out 包含每个时间步最后一层的隐藏状态，形状为 [batch, seq_len, hidden_size]。
        out, (h, c) = self.lstm(x, None if h is None else (h, c))
        # 映射得到每个时间步的均值及标准差（或负二项分布的 alpha）。
        parameters = self.linear(out)
        mu = parameters[..., :self.output_size]
        spread = F.softplus(parameters[..., self.output_size:]) + 1e-6
        if self.dist == "negative-binomial":
            mu = F.softplus(mu) + 1e-6
            if v is not None:
                mu = mu * v
                # 将参数还原到原始尺度：alpha 除以 sqrt(v)。
                spread = spread / torch.sqrt(v)
            # 负二项分布方差为 mu + alpha * mu^2；用 logits 避免相减造成数值不稳定。
            # PyTorch 的 probs 定义与维基百科中的 p 互补。
            dist = NegativeBinomial(total_count=spread.reciprocal(), logits=torch.log(mu) + torch.log(spread))
        else:
            if v is not None:
                mu = mu * v
                spread = spread * v
            dist = Normal(mu, spread)
        # 返回分布以计算似然，并返回状态供自回归预测使用。
        return dist, (h, c)
