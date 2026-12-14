"""Draw a static schedule comparison with actual anchor hits and the common cut marker."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from recheck import HERE, MANIFEST, SCORES, read

WIDTH = 1240
HEIGHT_PER_WINDOW = 119
PAD = 32
LEFT = 265
RIGHT = 1188
PALETTE = {"board":"#196c61","held":"#a03519","container":"#315da7","unknown":"#626977"}
NAMES = {"red_transfer":"固定 · 红椒入盒","pink_transfer":"固定 · 粉色切片入碗",
         "pov_carry":"移动 · 棕块落板","pov_release":"移动 · 棕块入容器",
         "pale_transfer":"移动 · 浅色切块入篮","fixed_landing":"固定 · 胡萝卜落板",
         "moving_landing":"移动 · 瓜条落板"}


def make_font(size, bold=False):
    f = Path("C:/Windows/Fonts") / ("msyhbd.ttc" if bold else "msyh.ttc")
    return ImageFont.truetype(str(f), size)


def main():
    m,s = read(MANIFEST),read(SCORES)
    rows = {(r["window"],r["arm"],r["frame"]):r for r in s["per_anchor"]
            if r["mode"]=="offline" and r["kind"]=="anchor"}
    image = Image.new("RGB",(WIDTH,130+HEIGHT_PER_WINDOW*len(m["windows"])),"#fcfcfa")
    draw = ImageDraw.Draw(image)
    title, body, small = make_font(28,True),make_font(16),make_font(14)
    draw.text((PAD,22),"等调用次数下的食材重检时序",font=title,fill="#102b3a")
    draw.text((PAD,65),"竖线表示调用源帧，圆点表示人工锚点。实心为定位命中，空心为该帧未命中。",
              font=body,fill="#334858")
    labels = ["触板","悬空","容器","未知"]
    for i,(state,color) in enumerate(PALETTE.items()):
        x=PAD+110*i
        draw.ellipse((x,98,x+11,109),fill=color)
        draw.text((x+17,93),labels[i],font=small,fill="#233947")
    draw.text((500,93),"红色虚线标记检测到的剪辑点",font=small,fill="#991d37")
    for i,w in enumerate(m["windows"]):
        top = 126+i*HEIGHT_PER_WINDOW
        draw.line((PAD,top,RIGHT,top),fill="#d5dbd8",width=1)
        draw.text((PAD,top+9),NAMES[w["id"]],font=body,fill="#102b3a")
        length = w["end"]-w["start"]
        def x(frame):
            return LEFT+(RIGHT-LEFT)*(frame-w["start"])/length
        for offset,arm,label,c in ((38,"periodic","定时","#182b42"),(73,"triggered","触发","#0b7684")):
            y=top+offset
            draw.line((LEFT,y,RIGHT,y),fill="#9aa9ac",width=1)
            draw.text((173,y-11),label,font=body,fill=c)
            for job in w["schedules"][arm]:
                px=x(job["frame"])
                draw.line((px,y-13,px,y+11),fill=c,width=3)
            for anchor in w["anchors"]:
                r=rows[w["id"],arm,anchor["frame"]]
                px=x(anchor["frame"])
                color=PALETTE[anchor["state"]]
                draw.ellipse((px-5,y-5,px+5,y+5),fill=color if r["matched"] else "#fcfcfa",outline=color,width=2)
        for cell in w["grid"]:
            if cell["activity"]["possible_cut"]:
                px=x(cell["frame"])
                for y in range(top+17,top+86,9):
                    draw.line((px,y,px,y+4),fill="#a52e49",width=2)
        draw.text((LEFT,top+92),"0 秒",font=small,fill="#475a63")
        duration=f"{length/w['fps']:.2f} 秒"
        draw.text((RIGHT-draw.textlength(duration,font=small),top+92),duration,font=small,fill="#475a63")
    image.save(HERE/"重检调用与命中时序.png")


if __name__ == "__main__":
    main()
