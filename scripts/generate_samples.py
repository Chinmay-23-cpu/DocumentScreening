"""Generate fictional, marked research samples and isolated grouped evaluation labels."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont
import qrcode
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from screening.samples import pixel_hash, decode

FONT_DIRS = [Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")]
PAPER = (241, 246, 239)
INK = (23, 51, 59)
TEAL = (24, 105, 104)
PIN = (170, 41, 122)
W, H = 1200, 820
PORTRAIT = [55, 185, 230, 235]
STAMP = [70, 475, 80, 80]
DUP = [177, 475, 80, 80]
TEXT = [330, 228, 670, 41]
SEED = hashlib.sha256(b"BIET public fictional demo signer v1").digest()


def font(size, mono=False, bold=False):
    names = ("consola.ttf", "DejaVuSansMono.ttf") if mono else (
        ("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf"))
    for folder in FONT_DIRS:
        for name in names:
            if (folder / name).is_file():
                return ImageFont.truetype(str(folder / name), size)
    raise RuntimeError("Install Arial/Consolas or DejaVu fonts.")


def digit(value):
    chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return str(sum((0 if c == "<" else chars.index(c)) * (7, 3, 1)[i % 3]
                   for i, c in enumerate(value)) % 10)


def mrz(profile, name, number, birth, bad=False):
    size = 36 if profile == "MRV-B" else 44
    surname, given = name.split()[-1], name.split()[0]
    first = (("P" if profile == "TD3" else "V") + "<XZZ" + surname + "<<" + given).ljust(size, "<")
    birth = birth.replace("-", "")[2:]
    valid = "340630"
    last = number + (str((int(digit(number))+1)%10) if bad else digit(number))
    last += "XZZ" + birth + digit(birth) + "F" + valid + digit(valid)
    if profile == "TD3":
        last += "<"*14 + "0"
        last += digit(last[:10] + last[13:20] + last[21:43])
    return [first, last.ljust(size, "<")]


def qr_image(name, birth, variant):
    payload = json.dumps([name if variant != "qr-mismatch" else "RISA FERN", birth, "3456"], separators=(",", ":")).encode()
    seed = SEED if variant != "qr-invalid" else b"D"*32
    sig = base64.urlsafe_b64encode(Ed25519PrivateKey.from_private_bytes(seed).sign(payload)).decode().rstrip("=")
    qr = qrcode.QRCode(box_size=4, border=4, error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data("DEMO1." + base64.urlsafe_b64encode(payload).decode().rstrip("=") + "." + sig)
    qr.make(fit=True)
    image = qr.make_image().convert("RGB")
    if variant == "qr-unreadable":
        ImageDraw.Draw(image).rectangle((42, 50, image.width-37, image.height-49), fill=PAPER)
    return image


def register(draw):
    for x, y in ((22,22),(1177,22),(1177,797),(22,797)):
        draw.rectangle((x-5,y-5,x+5,y+5), fill=PIN)
    # Distinguish the top left from equally spaced corners.
    draw.rectangle((35,17,46,27), fill=PIN)


def stamp_image():
    im = Image.new("RGB", (80,80), PAPER)
    d = ImageDraw.Draw(im)
    d.ellipse((3,3,76,76), outline=TEAL,width=4)
    d.polygon([(18,51),(31,26),(40,43),(47,31),(63,52)], fill=TEAL)
    d.line((21,59,60,59), fill=TEAL,width=3)
    return im


def create(kind, variant, identity, template):
    name, number, birth = identity
    image = Image.new("RGB",(W,H), PAPER)
    draw = ImageDraw.Draw(image)
    register(draw)
    draw.rectangle((51,51,1148,152), fill=INK)
    draw.text((73,66), "LIBRARY CARD" if kind=="Unknown" else kind.upper(), font=font(42,bold=True), fill="white")
    draw.text((75,119), "NORTH SOUND LABORATORY", font=font(19), fill=(162,219,199))
    draw.text((882,85), "Synthetic demo",font=font(29,bold=True),fill="white")
    draw.rounded_rectangle((55,185,284,419), radius=10, fill=(189,220,215))
    draw.ellipse((120,209,216,306),fill=(117,153,155))
    draw.polygon([(77,396),(97,349),(143,320),(192,320),(242,349),(264,396)],fill=(93,136,143))
    draw.text((57,428),"ARTIFICIAL PORTRAIT",font=font(17),fill=INK)
    image.paste(stamp_image(), STAMP[:2])
    profile = "TD3" if kind == "Passport" else "MRV-A" if kind == "Visa" else "Supporting"
    if variant == "mrv-b": profile = "MRV-B"
    if variant == "visual-only": profile = "Visual only"
    visible_name = "MARA REED" if variant == "discrepancy" else name
    rows = [("Name","name",visible_name)]
    if kind == "Passport":
        rows += [("Number","number",number),("Birth","dob",birth),("Expiry","expiry","2031-06-30" if variant=="discrepancy" else "2034-06-30"),
                 ("Nationality","nationality","XZZ"),("Sex","sex","F")]
    elif kind == "Visa":
        rows += [("Visa number","number","S45327684"),("Passport link","linked_passport",number),
                 ("Birth","dob",birth),("Valid from","valid_from","2027-01-01"),("Valid until","valid_until","2034-06-30"),
                 ("Stay","stay_duration","30 days"),("Category","category","VISIT")]
    elif kind=="Aadhaar":
        rows += [("Year of birth","yob",birth[:4])] if variant=="year-only" else [("Birth","dob",birth)]
        rows += [("Address","address","14 Fern Road"),("State","state","North Sound"),
                 ("Identifier","masked_id","XXXX XXXX 3456")]
    rows += [("Profile","profile",profile if kind!="Unknown" else "Library")]
    if kind == "Aadhaar" and variant != "qr-absent":
        qr = qr_image(name, birth, variant)
        image.paste(qr,(918,288))
    x = 338 if template=="harbor" else 353
    y = 190
    for label, _, val in rows:
        draw.text((x,y), f"{label}: {val}", font=font(28),fill=INK)
        y += 43
    draw.line((54,645,1145,645),fill=TEAL,width=3)
    lines=[]
    if profile in {"TD3","MRV-A","MRV-B"}:
        lines=mrz(profile,name,number,birth,variant=="checksum")
        for row, line in enumerate(lines):
            for i,c in enumerate(line):
                draw.text((62+i*24,668+row*48), c,font=font(34,mono=True),fill=INK)
    else:
        draw.text((60,677),"SUPPORTING EVIDENCE" if kind=="Aadhaar" else "VISUAL PROFILE",font=font(27,bold=True),fill=TEAL)
    draw.text((52,779),"Synthetic demo   /   BIET screening collection",font=font(17),fill=TEAL)
    regions={}
    if variant=="portrait":
        draw.rectangle((68,198,274,402),fill=(221,194,183),outline=(30,20,20),width=6)
        draw.ellipse((133,214,214,310),fill=(121,94,98))
        draw.rectangle((90,332,252,391),fill=(104,97,111))
        regions["portrait"]=[68,198,207,205]
    if variant=="text":
        draw.rectangle((330,228,998,268),fill=(255,242,182))
        draw.text((x+28,233),f"Number: {number}",font=font(28,bold=True),fill=INK)
        regions["text"]=TEXT
    if variant=="stamp":
        image.paste(stamp_image(),DUP[:2])
        regions["stamp"]=DUP
    if variant=="unreadable":
        draw.rectangle((60,658,1140,765), fill=PAPER)
        draw.text((64,690),"MRZ unreadable",font=font(24),fill=INK)
    if variant=="blur":
        image=image.filter(ImageFilter.GaussianBlur(3.7))
    if variant=="glare":
        draw.ellipse((490,195,783,399),fill="white")
    if variant=="pattern":
        for i in range(22):
            draw.line((62+i*10,570,66+i*10,585),fill=(184,213,202),width=2)
    if variant=="crop":
        image = image.crop((0,0,W,615))
    fmt="JPEG" if variant=="jpeg" else "PNG"
    out=BytesIO()
    image.save(out, format=fmt, **({"quality":85} if fmt=="JPEG" else {}))
    expected={key:value for _,key,value in rows}
    return out.getvalue(),expected,regions,lines


def main():
    demo = ("MARA VALE","K74268153","1994-08-17")
    held = ("NORI FERN","B83547269","1992-04-18")
    cases = {"Passport":["clean","discrepancy","portrait","text","stamp","checksum","unreadable","blur","glare","pattern","crop","jpeg","hit","possible","lost"],
             "Visa":["clean","mrv-b","visual-only","conflict"],"Aadhaar":["clean","year-only","qr-absent","qr-unreadable","qr-invalid","qr-mismatch"],
             "Unknown":["unsupported"]}
    ids = {"hit":("LYRA TEAL","R78346219","1991-03-18"),"possible":("LYRA TEAL","T38547261","1991-03-18"),
           "lost":("IONA WREN","J64287315","1995-08-07"),"conflict":("RISA FERN","F92763815","1993-04-11")}
    demo_dir, eval_dir=BASE/"samples",BASE/"evaluation"
    demo_dir.mkdir(exist_ok=True)
    (eval_dir/"images").mkdir(parents=True,exist_ok=True)
    ref=BASE/"screening"/"assets"
    ref.mkdir(exist_ok=True)
    stamp_image().save(ref/"stamp.png")
    glyphs=Image.new("L",(24*37,44),255)
    g=ImageDraw.Draw(glyphs)
    for i,c in enumerate("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ<"):
        g.text((i*24,0),c,font=font(34,mono=True),fill=0)
    glyphs.save(ref/"mrz-glyphs.png")
    catalog, manifest=[], []
    for kind, variants in cases.items():
        for variant in variants:
            sid=kind.lower()+"-"+variant
            data, expected, masks, lines=create(kind,variant,ids.get(variant,demo),"harbor")
            fn=sid+(".jpg" if variant=="jpeg" else ".png")
            (demo_dir/fn).write_bytes(data)
            catalog.append(dict(id=sid,title=kind+" · "+variant.replace("-"," ").title(),type=kind,file=fn,sha256=pixel_hash(decode(data))))
            if variant in {"hit","possible","lost","conflict"}: continue
            data, expected, masks, lines=create(kind,variant,held,"estuary")
            (eval_dir/"images"/fn).write_bytes(data)
            maskfile=None
            if masks:
                mask=Image.new("1",(W,H))
                md=ImageDraw.Draw(mask)
                for x,y,w,h in masks.values(): md.rectangle((x,y,x+w-1,y+h-1),fill=1)
                (eval_dir/"masks").mkdir(exist_ok=True)
                maskfile="masks/"+fn
                mask.save(eval_dir/maskfile)
            manifest.append(dict(file="images/"+fn,type=kind,variant=variant,template="estuary",identity="held-01",expected=expected,regions=masks,mask=maskfile))
    (demo_dir/"index.json").write_text(json.dumps(catalog,indent=2),encoding="utf-8")
    (eval_dir/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

