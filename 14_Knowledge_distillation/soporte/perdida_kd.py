"""BCE con targets combinados: temperatura fija 1 y comprobación de equivalencia."""
import torch
from torch import nn

def target_combinado(y,p_teacher,alpha):
    assert alpha in (0.,.5,1.)
    return (1-alpha)*y+alpha*p_teacher

def perdida_kd(logits,y,p_teacher,alpha):
    return nn.functional.binary_cross_entropy_with_logits(logits,target_combinado(y,p_teacher,alpha))

def verificar_equivalencia():
    """Prueba sin entrenar: valores y gradientes, float32/64, logits extremos y α fijados."""
    rows=[]
    for dtype in [torch.float32,torch.float64]:
        for alpha in [0.,.5,1.]:
            z=torch.tensor([-100.,-10.,-1.,0.,1.,10.,100.],dtype=dtype,requires_grad=True)
            y=torch.tensor([0.,1.,0.,1.,1.,0.,1.],dtype=dtype)
            t=torch.tensor([0.,.03,.3,.5,.8,.97,1.],dtype=dtype)
            direct=(1-alpha)*nn.functional.binary_cross_entropy_with_logits(z,y)+alpha*nn.functional.binary_cross_entropy_with_logits(z,t)
            mixed=perdida_kd(z,y,t,alpha)
            gd=torch.autograd.grad(direct,z,retain_graph=True)[0]
            gm=torch.autograd.grad(mixed,z)[0]
            atol=2e-5 if dtype==torch.float32 else 1e-12
            torch.testing.assert_close(direct,mixed,rtol=1e-6 if dtype==torch.float32 else 0,atol=atol)
            torch.testing.assert_close(gd,gm,rtol=0,atol=atol)
            rows.append({'dtype':str(dtype),'alpha':alpha,'max_delta_loss':abs(float(direct.detach()-mixed.detach())),
                'max_delta_gradiente':float(torch.max(torch.abs(gd-gm))),'atol':atol,'estado':'PASS'})
    return rows
