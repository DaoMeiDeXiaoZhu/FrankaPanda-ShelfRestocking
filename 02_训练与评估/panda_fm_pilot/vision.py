"""Shared camera preprocessing for the paired-frame FM pilot."""
import torch
import torch.nn.functional as F
from train_panda_vjepa_policy import IMAGENET_MEAN, IMAGENET_STD, load_frozen_encoder

def load_encoder(path,device="cuda:0"):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    net=load_frozen_encoder(str(path), device)
    net.register_buffer("rgb_mean", IMAGENET_MEAN.clone().to(device),persistent=False)
    net.register_buffer("rgb_std", IMAGENET_STD.clone().to(device),persistent=False)
    return net

@torch.no_grad()
def encode_pair(encoder,current,previous):
    """[B, 2 cameras, H, W, RGB] uint8 on device, global first. Output fp16."""
    if (current.shape!=previous.shape or current.shape[1:]!=(2,256,256,3) or
            current.dtype!=torch.uint8 or previous.dtype!=torch.uint8):
        raise ValueError("Need uint8 global/wrist pairs at 256 px")
    # On the 5090 the BF16 attention kernels at 1/2/4 pairs differ from
    # those at 8/16 pairs. Keep the tested batch geometry for closed loop
    # and the final partial batch in each clip, including single-scene use.
    n=len(current)
    if n>16 or n<1:
        raise ValueError("encode_pair expects 1..16 pairs")
    x=torch.stack((previous,current),dim=2)
    target=8 if n<=8 else 16
    if n!=target:
        x=torch.cat([x,x[-1:].expand(target-n,-1,-1,-1,-1,-1)],dim=0)
    x=x.flatten(0,1).permute(0,4,1,2,3)
    x=(x.float()/255.-encoder.rgb_mean)/encoder.rgb_std
    with torch.amp.autocast("cuda",dtype=torch.bfloat16):
        z=encoder(x)
    z=F.layer_norm(z.float(),(z.size(-1),))
    return z.reshape(target,512,1408)[:n].half()
