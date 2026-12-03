"""HSV object targets from RGB pixels and registered depth, without scene truth.

The largest connected component supplies a subpixel RGB centroid. Valid depth
samples in that component supply median optical Z. This estimates a visible
surface target, not the hidden geometric center of an object.
"""
import cv2
import numpy as np
import torch


def hsv_targets(rgb, xyz_rgb, registered_u, registered_v, valid, kr, rotation, translation,diagnostics=False):
    """Return blue/green XYZ in depth optical coordinates and confidence.

    RGB is [N,H,W,3] in [0,1]. xyz_rgb and registration are on the depth grid.
    Only the component labeling runs on CPU; projection stays on the device.
    Missing depth produces zero confidence rather than a fabricated location.
    """
    pixels=(rgb.detach().clamp(0,1)*255).byte().cpu().numpy()
    results=[];details=[]
    # The rendered green goal is deliberately translucent/pale (S about 40-72).
    # Blue remains saturated; independent thresholds avoid widening its mask.
    for lower,upper in (((100,128,38),(135,255,255)),((45,40,38),(90,255,255))):
        masks=[];centers=[];areas=[]
        for image in pixels:
            hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
            mask=cv2.inRange(hsv,np.array(lower,dtype=np.uint8),np.array(upper,dtype=np.uint8))
            count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,connectivity=8)
            index=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA])) if count>1 else 0
            area=int(stats[index,cv2.CC_STAT_AREA]) if index else 0
            if area<2:
                masks.append(np.zeros_like(mask));centers.append((0.,0.));areas.append(0)
            else:
                masks.append((labels==index).astype(np.uint8))
                centers.append(centroids[index]);areas.append(area)
        component=torch.as_tensor(np.stack(masks),device=rgb.device,dtype=torch.float32)
        centroid=rgb.new_tensor(np.asarray(centers))
        area=rgb.new_tensor(areas)
        h,w=rgb.shape[1:3]
        u=registered_u.round().long().clamp(0,w-1)
        v=registered_v.round().long().clamp(0,h-1)
        batch=torch.arange(len(rgb),device=rgb.device)[:,None,None]
        support=valid & component[batch,v,u].bool() & (area[:,None,None]>0)
        # Median excludes invalid samples. No dilation into unrelated background.
        depths=torch.where(support,xyz_rgb[...,2],torch.nan).flatten(1)
        z=depths.nanmedian(dim=1).values
        found=torch.isfinite(z)&(z>0)&(area>0)
        z=z.nan_to_num(0.)
        ray=torch.stack(((centroid[:,0]-kr[:,0,2])/kr[:,0,0],
                         (centroid[:,1]-kr[:,1,2])/kr[:,1,1],torch.ones_like(z)),-1)
        xyz=(ray*z[:,None]-translation)@rotation
        xyz=torch.where(found[:,None],xyz,torch.zeros_like(xyz))
        confidence=(area/8).clamp(0,1)*found.float()
        results.extend((xyz/4.,confidence[:,None]))
        if diagnostics:
            details.append({'component_area_rgb':areas,
                            'valid_depth_samples':support.sum((1,2)).cpu().tolist()})
    result=torch.cat(results,-1)
    return (result,dict(zip(('blue','green'),details))) if diagnostics else result
