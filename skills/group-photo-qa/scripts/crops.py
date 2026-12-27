import sys, os
from PIL import Image
im = Image.open(sys.argv[1]).convert("RGB"); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
W,H = im.size
t = im.copy(); t.thumbnail((1600,1600)); t.save(f"{out}/full.jpg")
for r,(a,b) in enumerate(((0,.6),(.4,1))):
    for c,(x,y) in enumerate(((0,.4),(.3,.7),(.6,1))):
        im.crop((int(x*W),int(a*H),int(y*W),int(b*H))).save(f"{out}/crop_{r}{c}.jpg", quality=93)
