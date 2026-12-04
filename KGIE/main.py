# import argparse
# from KGIE import train
# # import os
# # os.environ['CUDA_VISIBLE_DEVICES'] ='0'
#
# #解释器
# parser = argparse.ArgumentParser()
#
#
# ###############################################################
# ##########以下注释为通过手动切换的方式，切换数据集#####################
# ###############################################################
#
# # Movie-20m
# # parser.add_argument('--dataset', type=str, default='movie20')
# # parser.add_argument('--aggregator', type=str, default='sum')
# # parser.add_argument('--n_epochs', type=int, default=15)
# # parser.add_argument('--neighbor_sample_size', type=int, default=4)
# # parser.add_argument('--dim', type=int, default=16)
# # parser.add_argument('--n_iter', type=int, default=1)
# # parser.add_argument('--batch_size', type=int, default=4096)
# # parser.add_argument('--l2_weight', type=float, default=0.000001)
# # parser.add_argument('--lr', type=float, default=2e-2, help='learning rate')
# # args = parser.parse_args(['--l2_weight', '0.000001'])
#
# # Movie-1m
# # parser.add_argument('--dataset', type=str, default='movie1m')
# # parser.add_argument('--aggregator', type=str, default='sum')
# # parser.add_argument('--n_epochs', type=int, default=20)
# # parser.add_argument('--neighbor_sample_size', type=int, default=8)
# # parser.add_argument('--dim', type=int, default=16)
# # parser.add_argument('--n_iter', type=int, default=2)
# # parser.add_argument('--batch_size', type=int, default=32)
# # parser.add_argument('--l2_weight', type=float, default=0.005)
# # parser.add_argument('--lr', type=float, default=1e-3)
# # args = parser.parse_args(['--l2_weight', '0.005'])
#
# # Restaurant
# # parser.add_argument('--dataset', type=str, default='restaurant')
# # parser.add_argument('--aggregator', type=str, default='sum')
# # parser.add_argument('--n_epochs', type=int, default=20)
# # parser.add_argument('--neighbor_sample_size', type=int, default=4)
# # parser.add_argument('--dim', type=int, default=128)
# # parser.add_argument('--n_iter', type=int, default=1)
# # parser.add_argument('--batch_size', type=int, default=4096)
# # parser.add_argument('--l2_weight', type=float, default=0.000005)
# # parser.add_argument('--lr', type=float, default=2e-2)
# # args = parser.parse_args(['--l2_weight', '0.000005'])
#
# # Music
# # parser.add_argument('--dataset', type=str, default='music')
# # parser.add_argument('--aggregator', type=str, default='sum')
# # parser.add_argument('--n_epochs', type=int, default=20)
# # parser.add_argument('--neighbor_sample_size', type=int, default=4)
# # parser.add_argument('--dim', type=int, default=16)
# # parser.add_argument('--n_iter', type=int, default=2)
# # parser.add_argument('--batch_size', type=int, default=32)
# # parser.add_argument('--l2_weight', type=float, default=0.005)
# # parser.add_argument('--lr', type=float, default=1e-3)
# # args = parser.parse_args(['--l2_weight', '0.005'])
#
# # Yelp
# # parser.add_argument('--dataset', type=str, default='yelp')
# # parser.add_argument('--aggregator', type=str, default='concat')
# # parser.add_argument('--n_epochs', type=int, default=30)
# # parser.add_argument('--neighbor_sample_size', type=int, default=4)
# # parser.add_argument('--dim', type=int, default=16)
# # parser.add_argument('--n_iter', type=int, default=2)
# # parser.add_argument('--batch_size', type=int, default=32)
# # parser.add_argument('--l2_weight', type=float, default=0.005)
# # parser.add_argument('--lr', type=float, default=1e-3)
# # args = parser.parse_args(['--l2_weight', '0.005 '])
#
# # Book
# # parser.add_argument('--dataset', type=str, default='book')
# # parser.add_argument('--aggregator', type=str, default='sum')
# # parser.add_argument('--n_epochs', type=int, default=20)
# # parser.add_argument('--neighbor_sample_size', type=int, default=4)
# # parser.add_argument('--dim', type=int, default=16)
# # parser.add_argument('--n_iter', type=int, default=2)
# # parser.add_argument('--batch_size', type=int, default=32)
# # parser.add_argument('--l2_weight', type=float, default=1e-4)
# # parser.add_argument('--lr', type=float, default=5e-4)
# # args = parser.parse_args(['--l2_weight', '1e-4'])
#
#
# if __name__ == '__main__':
#
#     train(args)
import argparse
from KGIE import train


def build_args():
    """
    通过命令行参数切换数据集，例如：
      python main.py --dataset yelp --aggregator concat --n_epochs 30 \
                     --neighbor_sample_size 4 --dim 16 --n_iter 2 \
                     --batch_size 32 --l2_weight 0.005 --lr 1e-3

    各数据集推荐超参（参考原注释）：
      movie20   : aggregator=sum,  n_epochs=15, n_neighbor=4, dim=16,  n_iter=1, batch=4096, l2=1e-6,  lr=2e-2
      movie1m   : aggregator=sum,  n_epochs=20, n_neighbor=8, dim=16,  n_iter=2, batch=32,   l2=0.005, lr=1e-3
      restaurant: aggregator=sum,  n_epochs=20, n_neighbor=4, dim=128, n_iter=1, batch=4096, l2=5e-6,  lr=2e-2
      music     : aggregator=sum,  n_epochs=20, n_neighbor=4, dim=16,  n_iter=2, batch=32,   l2=0.005, lr=1e-3
      yelp      : aggregator=concat, n_epochs=30, n_neighbor=4, dim=16, n_iter=2, batch=32,   l2=0.005, lr=1e-3
      book      : aggregator=sum,  n_epochs=20, n_neighbor=4, dim=16,  n_iter=2, batch=32,   l2=1e-4,  lr=5e-4
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='yelp',
                        choices=['movie20', 'movie1m', 'music', 'book', 'restaurant', 'yelp'])
    parser.add_argument('--aggregator', type=str, default='sum',
                        choices=['sum', 'concat', 'max'])
    parser.add_argument('--n_epochs', type=int, default=30)
    parser.add_argument('--neighbor_sample_size', type=int, default=4)
    parser.add_argument('--dim', type=int, default=16)
    parser.add_argument('--n_iter', type=int, default=2)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--l2_weight', type=float, default=0.005)
    parser.add_argument('--lr', type=float, default=1e-3)
    return parser.parse_args()


if __name__ == '__main__':
    args = build_args()
    train(args)