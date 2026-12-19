import torch
class Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):return x.view_as(x)
    @staticmethod
    def backward(ctx,g):return -g

def test(device):
    torch.manual_seed(1000)
    head=torch.nn.Linear(8,2,bias=False,device=device)
    x=torch.randn(32,9,8,device=device,requires_grad=True)
    y=torch.randint(2,(32,2),device=device).float()
    def grads(reverse):
        v=x.mean(1)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(head(Reverse.apply(v) if reverse else v),y)
        return torch.autograd.grad(loss,(x,head.weight))
    a,b=grads(False);c,d=grads(True)
    assert a.norm()>0 and b.norm()>0
    torch.testing.assert_close(c,-a);torch.testing.assert_close(d,b)
    print('PASS GRL patch sign and head sign',device,a.norm().item(),b.norm().item())
if __name__=='__main__':
    import sys
    test(sys.argv[1])
