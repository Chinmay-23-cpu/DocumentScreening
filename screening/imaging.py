"""Local OCR and geometric evidence for the marked North Sound synthetic layout."""
import base64
import csv
from functools import lru_cache
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import perf_counter

import cv2
import numpy as np
from PIL import ImageDraw
from .samples import decode

ASSETS = Path(__file__).parent / "assets"
CANON = (1200, 820)
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ<"
PUBLIC = bytes.fromhex("fc1bb2a4ab3ddb7b9132a711e9f60d1b0f4cc8e232e1f67712795447aa612592")
cv2.setNumThreads(1)


class OCRFailure(RuntimeError):
    pass


class TesseractOCR:
    def __init__(self, checkpoint=None):
        self.checkpoint = checkpoint
        windows = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Tesseract-OCR/tesseract.exe"
        self.exe = os.environ.get("TESSERACT_CMD") or shutil.which("tesseract") or str(windows)

    def read(self, pixels, psm=6, alphabet=None):
        if self.checkpoint:
            self.checkpoint()
        success, encoded = cv2.imencode(".png", pixels)
        if not success:
            raise OCRFailure("Unable to prepare an OCR image.")
        args = [self.exe, "stdin", "stdout", "-l", "eng", "--psm", str(psm)]
        if alphabet:
            args += ["-c", "tessedit_char_whitelist=" + alphabet]
        if not Path(self.exe).exists() and not shutil.which(self.exe):
            try:
                from .wasm_ocr import read_tsv
                tsv = read_tsv(pixels, psm, alphabet)
            except (OSError, RuntimeError, subprocess.SubprocessError, ImportError) as exc:
                raise OCRFailure("English Tesseract OCR is unavailable or timed out.") from exc
        else:
            try:
                result = subprocess.run(args + ["tsv"], input=encoded.tobytes(), capture_output=True,
                                        timeout=18, check=True, env={**os.environ, "OMP_THREAD_LIMIT":"1"})
                tsv = result.stdout.decode("utf-8", "replace")
            except (OSError, subprocess.SubprocessError) as exc:
                raise OCRFailure("English Tesseract OCR is unavailable or timed out.") from exc
        if not tsv.startswith("level\t"):
            tsv = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n" + tsv
        groups = {}
        for row in csv.DictReader(StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
            if row.get("level") != "5" or not (row.get("text") or "").strip():
                continue
            key = (row["page_num"],row["block_num"],row["par_num"],row["line_num"])
            groups.setdefault(key, []).append(row)
        lines = []
        for words in groups.values():
            x,y=min(int(r["left"]) for r in words),min(int(r["top"]) for r in words)
            right=max(int(r["left"])+int(r["width"]) for r in words)
            bottom=max(int(r["top"])+int(r["height"]) for r in words)
            lines.append((" ".join(r["text"] for r in words),min(float(r["conf"]) for r in words),
                          [x,y,right-x,bottom-y]))
        return lines


def _probe(exe, language_path):
    im=np.full((86,250),255,np.uint8)
    cv2.putText(im,"READY",(8,63),cv2.FONT_HERSHEY_SIMPLEX,1.9,0,3)
    return any("READY" in text.upper() for text,_,_ in TesseractOCR().read(im,7))


def readiness():
    try:
        return _probe(TesseractOCR().exe, os.environ.get("TESSDATA_PREFIX"))
    except OCRFailure:
        return False


def align(rgb):
    red,green,blue = cv2.split(rgb)
    mask = ((red>105)&(red<215)&(green<95)&(blue>80)&(blue<165)).astype("uint8")
    _,_,stats,centroids=cv2.connectedComponentsWithStats(mask)
    centers=[c for s,c in zip(stats[1:],centroids[1:]) if 15 <= s[4] <= 900]
    if len(centers)!=5:
        return cv2.resize(rgb,CANON),np.diag([rgb.shape[1]/1200,rgb.shape[0]/820,1]),False
    pts=np.float32(centers)
    distances=np.linalg.norm(pts[:,None,:]-pts[None,:,:],axis=2)
    np.fill_diagonal(distances,np.inf)
    i,j=np.unravel_index(np.argmin(distances),distances.shape)
    # The asymmetric pair lies on the long top edge, with its outer member at the corner.
    other=[k for k in range(5) if k not in (i,j)]
    corners=sorted((i,j),key=lambda k:sum(distances[k,t] for t in other),reverse=True)
    tl=pts[corners[0]]
    bl,tr,br=sorted(other,key=lambda k:distances[corners[0],k])
    src=np.float32([tl,pts[tr],pts[br],pts[bl]])
    dst=np.float32([[22,22],[1177,22],[1177,797],[22,797]])
    transform=cv2.getPerspectiveTransform(src,dst)
    return cv2.warpPerspective(rgb,transform,CANON,borderMode=cv2.BORDER_REPLICATE),np.linalg.inv(transform),True


def _map(rect,inv,size):
    if rect is None: return None
    x,y,w,h=rect
    pts=cv2.perspectiveTransform(np.float32([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]]),inv)[0]
    lo=np.maximum(np.floor(pts.min(axis=0)).astype(int),0)
    hi=np.minimum(np.ceil(pts.max(axis=0)).astype(int),size)
    return [int(lo[0]),int(lo[1]),int(max(0,hi[0]-lo[0])),int(max(0,hi[1]-lo[1]))]


def finding(rule, status, message, group="document", region=None, points=0, field=None, source="Capture assessment"):
    return dict(rule_id=rule,version="1",outcome=status,severity="warning" if status in {"uncertain","fail"} else "info",
                source=source,field=field,region=region,explanation=message,
                action="Inspect the highlighted evidence." if region else "Review check details.", group=group, points=points)


def assess_capture(rgb,gray,aligned,size):
    detail=float(cv2.Laplacian(gray[177:600,320:880],cv2.CV_64F).var())
    white=np.all(rgb[185:600,320:865]>251,axis=2)
    frac=float(white.mean())
    problems=[]
    if not aligned: problems.append("layout corners missing or cropped")
    if min(size)<550: problems.append("resolution below 550 pixels")
    if detail<48: problems.append("low local sharpness")
    if frac>0.055: problems.append("clipped highlights across printed fields")
    return finding("capture.quality","uncertain" if problems else "pass",
                   ", ".join(problems).capitalize()+"." if problems else "All four corners present; sharpness and highlight coverage within demo limits."), bool(problems)


LABELS={"name":"name","number":"number","visa number":"number","passport link":"linked_passport","birth":"dob",
        "year of birth":"yob","expiry":"expiry","nationality":"nationality","sex":"sex","valid from":"valid_from",
        "valid until":"valid_until","stay":"stay_duration","category":"category","address":"address","state":"state",
        "identifier":"masked_id","profile":"profile"}


def _fields(lines):
    fields={}
    checksum_state=None
    for text,conf,rect in lines:
        label,sep,value=text.partition(":")
        key=LABELS.get(label.strip().lower())
        val=" ".join(value.strip().split())
        if not key or not sep or not val:
            continue
        if key=="masked_id":
            digits=re.sub(r"\D","",val)
            if len(digits)==12 and re.fullmatch(r"[\d -]+",val):
                from .rules import validate_verhoeff
                checksum_state=validate_verhoeff(digits)
            elif not re.fullmatch(r"[Xx*]{4}[ -]?[Xx*]{4}[ -]?\d{4}",val):
                checksum_state="uncertain"
            val="XXXX XXXX "+digits[-4:] if len(digits)>=4 else "Masked"
        if re.search(r"(?:\d[ -]?){12}",val): continue
        x,y,w,h=rect
        fields[key]=dict(value=val,normalized=val.upper(),confidence=round(max(0,conf),1),
                         region=[x+310,y+173,w,h],source="Printed label · Tesseract English",
                         review_state="review" if conf<75 else "extracted")
    return fields,checksum_state


@lru_cache(maxsize=1)
def glyphs():
    atlas=cv2.imread(str(ASSETS/"mrz-glyphs.png"),cv2.IMREAD_GRAYSCALE)
    return np.array([atlas[:,i*24:(i+1)*24]<150 for i in range(len(ALPHABET))])


def read_mrz(gray,ocr):
    """Two bounded readings: MRZ-font template OCR and independent Tesseract recognition."""
    ref=glyphs()
    out=[]
    scores=[]
    recognized=[]
    for y in [668,716]:
        strip=gray[y:y+44,62:62+44*24]
        cells=np.array([strip[:,i*24:(i+1)*24]<145 for i in range(44)])
        nonblank=np.where(cells.sum(axis=(1,2))>12)[0]
        if not len(nonblank): continue
        length=int(nonblank[-1])+1
        if length not in (36,44): continue
        # Deskew may shift a glyph by a pixel. Jaccard overlap is conservative on unknown shapes.
        union=np.logical_or(cells[:length,None],ref).sum(axis=(2,3))
        overlap=np.logical_and(cells[:length,None],ref).sum(axis=(2,3))/np.maximum(union,1)
        ids=overlap.argmax(axis=1)
        line="".join(ALPHABET[i] for i in ids)
        out.append(line)
        scores.append(float(overlap.max(axis=1).min()*100))
        recognized.append("".join(t.replace(" ","") for t,_,_ in ocr.read(strip,7,ALPHABET)))
    return out,round(min(scores,default=0),1), bool(out and out==recognized)


def visual_checks(rgb, gray, usable):
    result=[]
    defs=[("portrait",[55,185,230,235]),("text",[326,227,676,44]),("stamp",[160,454,148,121])]
    for family,rect in defs:
        x,y,w,h=rect
        if not usable:
            result.append(finding("visual."+family,"unavailable","Layout alignment or capture quality insufficient for local comparison.",
                                  "visual",source="OpenCV fictional layout"))
            continue
        patch=rgb[y:y+h,x:x+w]
        if family=="portrait":
            # Strong paired edges at the portrait inset compared with the project's flat illustration frame.
            p=cv2.Canny(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY),55,145)
            edge=max(float(p[15:210,i:i+2].any(axis=1).mean()) for i in range(6,29))
            flag=edge>0.68
            evidence_map=p.astype(np.float32)/255
            why=f"Inset vertical edge spans {edge:.0%} of the portrait band (threshold 68%)."
        elif family=="text":
            bg=np.median(rgb[276:311,895:980].reshape(-1,3),axis=0)
            dist=np.linalg.norm(patch.astype(float)-bg,axis=2)
            changed=float(((dist>34)&(patch.mean(axis=2)>145)).mean())
            ink=np.where(patch.mean(axis=2)<90)
            offset=int(np.min(ink[1])) if len(ink[1]) else 0
            flag=changed>0.40 and offset>18
            evidence_map=((dist>34)&(patch.mean(axis=2)>145)).astype(np.float32)
            why=f"{changed:.0%} of the row has a different light background; text begins {offset}px inside the comparison band."
        else:
            template=cv2.imread(str(ASSETS/"stamp.png"),cv2.IMREAD_GRAYSCALE)
            match=cv2.matchTemplate(gray[y:y+h,x:x+w],template,cv2.TM_CCOEFF_NORMED)
            _,score,_,loc=cv2.minMaxLoc(match)
            first=cv2.matchTemplate(gray[466:565,60:157],template,cv2.TM_CCOEFF_NORMED).max()
            flag=score>0.90 and first>0.90
            if flag:
                rect=[x+loc[0],y+loc[1],80,80]
                rx,ry,rw,rh=rect
                evidence_map=np.minimum(1-template/255,1-gray[ry:ry+rh,rx:rx+rw]/255)
            why=f"Secondary stamp similarity {score:.2f}, primary {first:.2f}; both must exceed 0.90."
        result.append(finding("visual."+family,"fail" if flag else "pass",why,"visual",rect if flag else None,
                              15 if flag else 0,source="OpenCV fictional layout"))
        if flag:
            # Aggregate local evidence into cells without storing a crop.
            grid=cv2.resize(evidence_map,(8,5),interpolation=cv2.INTER_AREA)
            cells=[]
            rx,ry,rw,rh=rect
            for row,col in zip(*np.where(grid>0.025)):
                left,top=rx+int(col)*rw//8,ry+int(row)*rh//5
                right,bottom=rx+(int(col)+1)*rw//8,ry+(int(row)+1)*rh//5
                cells.append({"region":[left,top,right-left,bottom-top],
                              "strength":round(float(grid[row,col]),3)})
            result[-1]["heatmap"]=cells
    return result


def _unbase(value):
    return base64.urlsafe_b64decode(value+"="*(-len(value)%4))


def qr_check(rgb,fields):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.exceptions import InvalidSignature
    x,y,w,h=908,255,276,318
    patch=rgb[y:y+h,x:x+w]
    dark=np.all(patch<65,axis=2)
    qr_present=float(dark.mean())>0.012
    if not qr_present:
        return finding("qr.demo","unavailable","No demo QR present.",source="Pinned demo QR")
    try:
        text,_,_=cv2.QRCodeDetector().detectAndDecode(cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY))
        if not text: raise ValueError
        prefix,data,sig=text.split(".")
        if prefix!="DEMO1": raise ValueError
        raw=_unbase(data)
        Ed25519PublicKey.from_public_bytes(PUBLIC).verify(_unbase(sig),raw)
        name,birth,last=json.loads(raw)
        def val(k):
            field=fields.get(k,{})
            return field.get("value","").upper() if field.get("confidence",0)>=75 else ""
        pairs=[(val("name"),name),(val("dob"),birth),(val("yob"),birth[:4]),(val("masked_id")[-4:],last)]
        comparable=[a==b for a,b in pairs if a and b]
        if len(comparable)<3: state,message="uncertain","Demo signature valid; printed comparison incomplete."
        elif not all(comparable): state,message="fail","Demo signature valid; printed claims disagree."
        else: state,message="pass","Demo signature valid; name, birth precision and final four digits agree."
    except InvalidSignature:
        state,message="fail","Invalid signature under the pinned fictional demo key."
    except (ValueError,TypeError,UnicodeError,cv2.error):
        state,message="unavailable","Demo QR area present but unreadable or unsupported."
    return finding("qr.demo",state,message,region=[x,y,w,h],points=18 if state=="fail" else 0,source="Pinned demo QR")


def redacted_image(original, inv, inferred):
    redacted=original.copy()
    draw=ImageDraw.Draw(redacted)
    zones=[[435,231,492,41],[53,656,1095,111]]
    if inferred=="Visa": zones.append([435,273,492,42])
    for zone in zones:
        x,y,w,h=_map(zone,inv,original.size)
        draw.rectangle((x,y,x+w-1,y+h-1),fill=(73,94,98))
    return redacted


def analyze(data, override=None, *, ocr=None, checkpoint=None):
    start=perf_counter()
    if checkpoint:
        checkpoint()
    engine=ocr if ocr is not None else TesseractOCR(checkpoint)
    original=decode(data)
    rgb,inv,aligned=align(np.asarray(original))
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    # A light median filter on the field image suppresses isolated capture specks.
    capture,poor=assess_capture(rgb,gray,aligned,original.size)
    t1=perf_counter()
    header=" ".join(t for t,_,_ in engine.read(255-gray[55:118,59:600],7)).upper()
    inferred=next((k for k in ("Passport","Visa","Aadhaar") if k.upper() in header),"Unknown")
    kind=override or inferred
    if kind not in {"Passport","Visa","Aadhaar","Unknown"}: raise ValueError("Unsupported document type.")
    fields,checksum=_fields(engine.read(cv2.medianBlur(gray[173:638,310:900],3)))
    lines,confidence,confirmed=([],0,False)
    confirmed_fields=[]
    if kind in {"Passport","Visa"} and fields.get("profile",{}).get("value","").lower()!="visual only":
        lines,confidence,confirmed=read_mrz(gray,engine)
        if len(lines)==2 and not poor and confidence>=75:
            from .rules import parse_mrz
            try:
                failed = [k for k,passed in parse_mrz(lines)["checks"].items() if not passed]
            except ValueError:
                failed = []
            for k,(first,last) in {"number":(0,10),"dob":(13,20),"expiry":(21,28)}.items():
                if k not in failed:
                    continue
                crop=gray[712:761,60+24*first:62+24*last]
                read=engine.read(crop,7,ALPHABET if k=="number" else "0123456789<")
                if len(read)==1 and read[0][0]==lines[1][first:last] and read[0][1]>=75:
                    confirmed_fields.append(k)
    if checkpoint:
        checkpoint()
    t2=perf_counter()
    checks=[capture,*visual_checks(rgb,gray,aligned and not poor and inferred in {"Passport","Visa","Aadhaar"})]
    if kind=="Aadhaar":
        checks.extend([qr_check(rgb,fields),finding("qr.uidai","unavailable","UIDAI Secure QR verification unavailable.",source="UIDAI Secure QR"),
                       finding("identifier.verhoeff","unavailable" if checksum is None else "uncertain" if checksum=="uncertain" else "pass" if checksum else "fail",
                               "Masked identifier; checksum unavailable." if checksum is None else "Check the printed identifier using the in-memory length and Verhoeff check.",
                               field="masked_id",source="Printed identifier")])
    if inferred=="Unknown": checks.append(finding("layout.unknown","uncertain","English heading did not identify a supported layout."))
    for field in fields.values(): field["region"]=_map(field["region"],inv,original.size)
    for f in checks:
        f["required"] = f["rule_id"] in {"capture.quality","layout.unknown"} or (f["rule_id"]=="qr.demo" and f["region"] is not None)
        f["region"]=_map(f["region"],inv,original.size)
        for cell in f.get("heatmap",[]):
            cell["region"]=_map(cell["region"],inv,original.size)
    preview=None
    # Only fingerprint-admitted library content reaches persistence. Suppress identifier profiles and ambiguous classifications.
    if inferred in {"Visa","Passport"} and kind in {"Visa","Passport"} and aligned and "masked_id" not in fields:
        redacted=redacted_image(original, inv, inferred)
        buf=BytesIO()
        redacted.save(buf,"PNG")
        preview=buf.getvalue()
    end=perf_counter()
    return dict(type=kind,inferred_type=inferred,fields=fields,mrz=lines,mrz_lines=lines,mrz_confidence=confidence,
                mrz_confirmed=confirmed and not poor,mrz_confirmed_fields=confirmed_fields,
                mrz_region=_map([55,655,1090,106],inv,original.size) if lines and aligned else None,
                poor_capture=poor,findings=checks,preview=preview,width=original.width,height=original.height,
                timings={"preprocess_ms":round((t1-start)*1000,1),"ocr_ms":round((t2-t1)*1000,1),
                         "visual_qr_preview_ms":round((end-t2)*1000,1),"total_ms":round((end-start)*1000,1)})

