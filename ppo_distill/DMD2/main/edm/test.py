import torch
# a= torch.tensor(0.57)
# b=torch.tensor(0.7)
# c=torch.clamp(a*b,min=1e-7)
# print((1-a)/c)
import statistics
# a=[]
# b=0.1
# c=0.2
# d=0.3
# a.append(b)
# a.append(c)
# a.append(d)
# a=torch.tensor(a)
# # 
# print((0.3-statistics.mean(a))/statistics.variance(a))
# e=0.2-torch.log(torch.mean(a))-1.0
# print(e)
# print(0.25*1.2)
# a= torch.randn(32,3,64,64)
# a=torch.tensor([-0.01,-0.02])
# b=torch.exp(a[0])/torch.exp(a[1])
# print(b)
# a=torch.tensor([0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0])
# d=torch.tensor(1.0)
# b=a.reshape(-1,1,1,1)
# c=torch.abs(b-d).mean()
# print(c)
# a = torch.tensor(0.899723)
# # 
# pred_realism_on_fake=torch.tensor([0.5,0.3,0.1,0.9])
# adv2=torch.where(pred_realism_on_fake>=0.5,torch.ones_like(pred_realism_on_fake),-torch.ones_like(pred_realism_on_fake))
# b = torch.clamp(a,0.9,1.2)
# print(adv2)
# def convert_small_negatives_by_quantile(tensor, ratio=1.0):
#     """
#     将较小的负数转为0，保留较大的负数
#     ratio: 转换比例，0.5表示大约50%的负数会被转为0
#     """
#     negative_mask = tensor < 0
#     negatives = tensor[negative_mask]
    
#     if len(negatives) == 0:
#         return tensor.clone()
    
#     # 计算负数的分位数
#     quantile_val = torch.quantile(negatives.abs(), ratio)
    
#     # 创建结果张量
#     result = tensor.clone()
    
#     # 将绝对值小于等于分位数的负数转为相反数（即较小的负数转为正数）
#     small_neg_mask = negative_mask & (tensor.abs() <= quantile_val)
#     result[small_neg_mask] = -result[small_neg_mask]  # 取相反数
    
#     return result
# a= torch.tensor([-0.01,-0.02,-0.9,-0.7,-1.3])
# print(convert_small_negatives_by_quantile(a))
# import torch
# import bluefog.torch as bf

# bf.init()
# x = torch.Tensor([bf.rank()])
# for _ in range(100):
#    x = bf.neighbor_allreduce(x)
# print(f"{bf.rank()}: Average value of all ranks is {x}")import torch
print(torch.cuda.is_available())
print(torch.distributed.is_nccl_available())