import cv2, numpy as np
import swap_faces as sf
orig=cv2.imread('faces_input/18_castle_banquet.jpg'); v9=cv2.imread('faces_output/versions/castle_table_complete_v9.jpg')
H,W=orig.shape[:2]
BOX9=[916,303,48,48]; BOX10=[973,308,59,59]; BOX8=[830,285,60,60]; BOX11=[1036,343,69,69]
def scale_mask(mask,pts2,scale):
    cx,cy=pts2.mean(axis=0); return cv2.warpAffine(mask,cv2.getRotationMatrix2D((int(cx),int(cy)),0,scale),(W,H))
def oval_mask(tpts,scale=1.06):
    ov=sf.oval_points(tpts).reshape(-1,2)
    m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[ov.reshape(-1,1,2).astype(np.int32)],255)
    if scale!=1.0: m=scale_mask(m,ov,scale)
    return m
def pp_M(spts,tpts):
    si1,si2=np.array(spts[468]),np.array(spts[473]); ti1,ti2=np.array(tpts[468]),np.array(tpts[473])
    smid=(si1+si2)/2; tmid=(ti1+ti2)/2
    scale=np.hypot(*(ti2-ti1))/max(1e-6,np.hypot(*(si2-si1)))
    R=scale*np.eye(2); return np.hstack([R,(tmid-R@smid).reshape(2,1)])
t9=sf.landmarks(orig,BOX9); t10=sf.landmarks(orig,BOX10); t8=sf.landmarks(orig,BOX8); t11=sf.landmarks(orig,BOX11)
src9=cv2.imread('faces_input/07_woman_redblonde_black.jpg'); s9=sf.landmarks(src9)
M9=pp_M(s9,t9); hm9=cv2.imread('faces_output/masks/hairmask_crop9.png',cv2.IMREAD_GRAYSCALE)
whm9=cv2.warpAffine(hm9,M9,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
mask9=np.maximum((whm9>100).astype(np.uint8)*255,oval_mask(t9,1.06))
mask9=np.minimum(mask9,255-oval_mask(t8,1.03))
outer=np.array([(975,305),(988,296),(1010,291),(1030,298),(1043,318),(1048,348),(1044,378),(1035,400),(1026,405),(1000,408),(986,404),(976,392),(971,368),(970,342),(972,320)],np.int32)
poly=np.zeros((H,W),np.uint8); cv2.fillPoly(poly,[outer],255)
neckrect=np.zeros((H,W),np.uint8); cv2.fillPoly(neckrect,[np.array([(995,360),(1024,360),(1024,415),(995,415)],np.int32)],255)
hair10=np.minimum(poly,255-oval_mask(t10,1.18)); hair10=np.minimum(hair10,255-neckrect)
mask10=np.maximum(hair10,oval_mask(t10,1.06))
mask10=np.minimum(mask10,255-oval_mask(t11,1.04)); mask10=np.minimum(mask10,255-oval_mask(t8,1.03))
src8=cv2.imread('faces_input/11_woman_curly_grey.jpg'); s8p=sf.landmarks(src8)
M8=pp_M(s8p,t8); hm8=cv2.imread('faces_output/masks/hairmask_crop8.png',cv2.IMREAD_GRAYSCALE)
whm8=cv2.warpAffine(hm8,M8,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
mask8head=np.maximum((whm8>100).astype(np.uint8)*255,oval_mask(t8,1.10))
t8v=sf.landmarks(v9,BOX8); t11v=sf.landmarks(v9,BOX11)
def falloff2(mask,fade,sigma=4.0):
    inv=(mask==0).astype(np.uint8)
    dist=cv2.distanceTransform(inv,cv2.DIST_L2,5)
    w=np.clip(1.0-dist/float(fade),0,1).astype(np.float32); w[mask>0]=1.0
    return cv2.GaussianBlur(w,(0,0),sigmaX=sigma,sigmaY=sigma)
w8p=falloff2(np.maximum(mask8head,oval_mask(t8v,1.18)),6,1.5)*(1-falloff2(mask9,4,1.5))
box11m=np.zeros((H,W),np.uint8); cv2.fillPoly(box11m,[np.array([(1042,330),(1110,330),(1110,395),(1042,395)],np.int32)],255)
w11p=falloff2(np.maximum(oval_mask(t11v,1.18),box11m),8,2.0)*(1-falloff2(mask10,4,1.5))
d9=(20,0); d10=(-13,0); fade=26; sigma=4.0
w9f=falloff2(mask9,fade,sigma); w10f=falloff2(mask10,fade,sigma)
dx=(d9[0]*w9f*(1-w10f)+d10[0]*w10f).astype(np.float32)
dy=(d9[1]*w9f*(1-w10f)+d10[1]*w10f).astype(np.float32)
protect=np.clip(1-w8p,0,1)*np.clip(1-w11p,0,1); dx*=protect; dy*=protect
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
mapx=xx-dx; mapy=yy-dy
out=cv2.remap(v9,mapx,mapy,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
# rigid paste S10 head (occluder) from v9
Mt=np.array([[1,0,d10[0]],[0,1,d10[1]]],dtype=np.float32)
warped=cv2.warpAffine(v9.astype(np.float32),Mt,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
wm=cv2.warpAffine(mask10,Mt,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
mf=cv2.GaussianBlur(wm.astype(np.float32)/255.0,(0,0),sigmaX=1.4,sigmaY=1.4); a=mf[...,None]
out=np.clip(warped*a+out.astype(np.float32)*(1-a),0,255).astype(np.uint8)
def peak_fill(img,mask,dx_,dy_,src_off,ymax=318):
    wmask=cv2.remap(mask,mapx,mapy,interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    Mtr=np.array([[1,0,dx_],[0,1,dy_]],dtype=np.float32)
    rmask=cv2.warpAffine(mask,Mtr,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    peak=((wmask>128)&(rmask<=128)).astype(np.uint8)*255; peak[ymax:,:]=0
    peak=cv2.dilate(peak,np.ones((3,3),np.uint8)); peak[ymax:,:]=0
    Mt2=np.array([[1,0,-src_off[0]],[0,1,-src_off[1]]],dtype=np.float32)
    sampled=cv2.warpAffine(img.astype(np.float32),Mt2,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    af=cv2.GaussianBlur(peak.astype(np.float32)/255.0,(0,0),sigmaX=2,sigmaY=2)[...,None]
    return np.clip(sampled*af+img.astype(np.float32)*(1-af),0,255).astype(np.uint8),int((peak>0).sum())
out,n9p=peak_fill(out,mask9,20,0,(-15,-30))
out,n10p=peak_fill(out,mask10,-13,0,(20,-30))
print("peakfill px",n9p,n10p)
cv2.imwrite('faces_output/castle_table_complete_v11.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,96])
d=np.abs(out.astype(int)-v9.astype(int)).max(axis=2)
zone=np.zeros(d.shape,bool); zone[240:470,840:1120]=True
print(f"v11 vs v9 outside zone x840-1120/y240-470: px>15={int((d[~zone]>15).sum())} max={int(d[~zone].max())}")
print(f"inside zone: px>15={int((d[zone]>15).sum())}/{int(zone.sum())} ({100*(d[zone]>15).mean():.1f}%)")
for nm,box in [('S9',BOX9),('S10',BOX10)]:
    for tag,im in [('v9',v9),('v11',out)]:
        tp=sf.landmarks(im,box)
        if tp: print(f"{nm} {tag} irisMid=({(tp[468][0]+tp[473][0])/2:.1f},{(tp[468][1]+tp[473][1])/2:.1f}) irisDist={np.hypot(tp[473][0]-tp[468][0],tp[473][1]-tp[468][1]):.1f}")
        else: print(f"{nm} {tag} landmarks FAILED")
def zoom2(im): return cv2.resize(im[250:450,860:1090],(460,400),interpolation=cv2.INTER_CUBIC)
def zoom4(im): return cv2.resize(im[265:450,875:1080],(820,740),interpolation=cv2.INTER_CUBIC)
v10img=cv2.imread('faces_output/castle_table_complete_v10.jpg')
d10v=np.abs(out.astype(int)-v10img.astype(int)).max(axis=2)
print(f"v11 vs v10 outside zone: px>15={int((d10v[~zone]>15).sum())} max={int(d10v[~zone].max())}")
sheet=np.hstack([zoom2(v10img),zoom2(out)])
cv2.putText(sheet,"v10 +17/-10",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0,255,0),2)
cv2.putText(sheet,"v11 +20/-13 kak v originale",(470,30),cv2.FONT_HERSHEY_SIMPLEX,0.85,(0,255,0),2)
cv2.imwrite('faces_output/tests/castle_v10v11_overlap.jpg',sheet,[cv2.IMWRITE_JPEG_QUALITY,92])
cv2.imwrite('/tmp/v11_big.jpg',zoom4(out),[cv2.IMWRITE_JPEG_QUALITY,92])
print("saved v11 + strips")
