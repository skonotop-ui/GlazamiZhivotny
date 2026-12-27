import sys, json, os
from PIL import Image, ImageFilter, ImageChops, ImageEnhance, ImageDraw
layers, cfg, out = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
W,H = cfg["size"]; YT = cfg["table_y"]
hall = Image.open(os.path.join(layers,cfg["background"])).convert("RGB")
can = hall.resize((W,H), Image.LANCZOS)
src = hall.crop(tuple(cfg["table_crop"]))
src = src.resize((int(src.width*250/src.height),250), Image.LANCZOS)
top = Image.new("RGB",(W-120,250))
for x in range(0,top.width,src.width): top.paste(src,(x,0))
sh = Image.new("L",(W,H),0); ImageDraw.Draw(sh).rectangle((40,YT+200,W-40,H), fill=215)
can = Image.composite(Image.new("RGB",(W,H),(8,5,3)), can, sh.filter(ImageFilter.GaussianBlur(70)))
can.paste(top,(60,YT))
d = ImageDraw.Draw(can)
d.rectangle((60,YT+250,W-60,YT+340), fill=(38,23,14))
for x in (170,W//3,2*W//3,W-290): d.rectangle((x,YT+340,x+110,H), fill=(30,18,11))
P = cfg["people"]; n = len(P)
order = [i for k in range((n+1)//2) for i in dict.fromkeys((k,n-1-k))]
for i in order:
    p = P[i]; im = Image.open(os.path.join(layers,p["file"])).convert("RGBA")
    s = cfg["head_px"]/p["head"]
    im = im.resize((int(im.width*s),int(im.height*s)), Image.LANCZOS); w,h = im.size
    a = im.getchannel("A").filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(1.2))
    y0, y1 = int(p["table_start"]*h), int(p["cut"]*h)+14
    ramp = Image.new("L",(1,h))
    for y in range(h):
        ramp.putpixel((0,y), 255 if y<y0 else int(255*max(0,min(1,(y1-y)/max(1,(y1-y0)*.55)))))
    a = ImageChops.multiply(a, ramp.resize((w,h)))
    cx = 230 + (W-460)*(i/(n-1) if n>1 else .5)
    can.paste(ImageEnhance.Brightness(im.convert("RGB")).enhance(.93), (int(cx-w/2), YT-y0), a)
can.save(out, quality=94)
