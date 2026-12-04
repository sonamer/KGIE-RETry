import torch
import random
from tqdm import tqdm
from aggregator import Aggregator


def _to_long(x):
    """将任意可迭代/标量统一转为 torch.long 张量（PyTorch 2.x 推荐写法）。"""
    return torch.as_tensor(x, dtype=torch.long)


class KGIE(torch.nn.Module):
    def __init__(self, num_user, num_ent, num_rel, kg, args, device, uAndR, iAndU):
        super(KGIE, self).__init__()
        self.num_user = num_user
        self.num_ent = num_ent
        self.num_rel = num_rel
        self.n_iter = args.n_iter
        self.batch_size = args.batch_size
        self.dim = args.dim
        self.n_neighbor = args.neighbor_sample_size
        self.kg = kg
        self.uAndR = uAndR
        self.iAndU = iAndU
        self.device = device
        self.aggregator = Aggregator(self.batch_size, self.dim, args.aggregator)
        self._gen_adj()
        self.usr = torch.nn.Embedding(num_user, args.dim)
        self.ent = torch.nn.Embedding(num_ent, args.dim)
        self.rel = torch.nn.Embedding(num_rel, args.dim)
        self.conv = torch.nn.Conv2d(self.n_neighbor, 1, 3, 1, 1)

    def _gen_adj(self):
        # 用 zeros 代替 empty：若某些实体未在 kg 中出现，也不会读到未定义值
        self.adj_ent = torch.zeros(self.num_ent, self.n_neighbor, dtype=torch.long)
        self.adj_rel = torch.zeros(self.num_ent, self.n_neighbor, dtype=torch.long)
        for e in tqdm(self.kg, total=len(self.kg), desc='Gets the KG adjacency matrix'):
            if len(self.kg[e]) >= self.n_neighbor:
                neighbors = random.sample(self.kg[e], self.n_neighbor)
            else:
                neighbors = random.choices(self.kg[e], k=self.n_neighbor)
            # PyTorch 2.x：torch.LongTensor(...) 已弃用，使用 torch.as_tensor
            self.adj_ent[e] = _to_long([ent for _, ent in neighbors])
            self.adj_rel[e] = _to_long([rel for rel, _ in neighbors])

    def forward(self, u, v):
        batch_size = u.size(0)
        if batch_size != self.batch_size:
            self.batch_size = batch_size

        useradj = torch.zeros(self.batch_size, self.n_neighbor, dtype=torch.long).to(self.device)
        itemadj = torch.zeros(self.batch_size, self.n_neighbor, dtype=torch.long).to(self.device)

        for k, user in enumerate(u):
            if user.item() in self.uAndR:
                useradj[k] = _to_long(self.uAndR[user.item()])
            elif k == 0:
                useradj[k] = torch.zeros(self.n_neighbor, dtype=torch.long)
            else:
                useradj[k] = useradj[k - 1]

        for q, items in enumerate(v):
            if items.item() in self.iAndU:
                itemadj[q] = _to_long(self.iAndU[items.item()])
            else:
                itemadj[q] = torch.zeros(self.n_neighbor, dtype=torch.long)

        uAndj_Embeddings = self.rel(useradj)
        iAndj_Embeddings = self.usr(itemadj)

        u = u.view((-1, 1))
        v = v.view((-1, 1))
        user_embeddings = self.usr(u)
        user_embeddings = user_embeddings * uAndj_Embeddings
        user_embeddings = user_embeddings.unsqueeze(dim=3)
        user_embeddings = self.conv(user_embeddings)
        # 显式 squeeze(1).squeeze(-1)，避免 batch=1 时 .squeeze() 把 batch 维也挤掉
        user_embeddings = user_embeddings.squeeze(1).squeeze(-1)

        entities, relations = self._get_neighbors(v)
        item_embeddings = self._aggregate(
            user_embeddings, entities, relations, uAndj_Embeddings
        )
        item_embeddings = item_embeddings.unsqueeze(dim=1)
        item_embeddings = item_embeddings * iAndj_Embeddings
        item_embeddings = item_embeddings.unsqueeze(dim=3)
        item_embeddings = self.conv(item_embeddings).squeeze(1).squeeze(-1)

        scores = (user_embeddings * item_embeddings).sum(dim=1)
        return torch.sigmoid(scores)

    def _get_neighbors(self, v):
        entities = [v]
        relations = []
        for h in range(self.n_iter):
            neighbor_entities = _to_long(self.adj_ent[entities[h].cpu()]).view(
                (self.batch_size, -1)
            ).to(self.device)
            neighbor_relations = _to_long(self.adj_rel[entities[h].cpu()]).view(
                (self.batch_size, -1)
            ).to(self.device)
            entities.append(neighbor_entities)
            relations.append(neighbor_relations)
        return entities, relations

    def _aggregate(self, user_embeddings, entities, relations, uandj):
        entity_vectors = [self.ent(entity) for entity in entities]
        relation_vectors = [self.rel(relation) for relation in relations]
        for i in range(self.n_iter):
            entity_vectors_next_iter = []
            for hop in range(self.n_iter - i):
                vector = self.aggregator(
                    self_vectors=entity_vectors[hop],
                    neighbor_vectors=entity_vectors[hop + 1].view(
                        (self.batch_size, -1, self.n_neighbor, self.dim)
                    ),
                    neighbor_relations=relation_vectors[hop].view(
                        (self.batch_size, -1, self.n_neighbor, self.dim)
                    ),
                    user_embeddings=user_embeddings,
                    u_and_j=uandj,
                )
                entity_vectors_next_iter.append(vector)
            entity_vectors = entity_vectors_next_iter
        return entity_vectors[0].view((self.batch_size, self.dim))