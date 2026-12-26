"""pptxgenjs 做不到的後處理：寫入主題色、指定中文字型、設定中文避頭尾。"""
import os
import re
import zipfile

COLORS = dict(dk1="0D2A4A", lt1="F2F7FF", dk2="123660", lt2="A9C4E4", accent1="FFB547", accent2="7FA9D6",
              accent3="5F8DBF", accent4="2C5A8C", accent5="9BE0C5", accent6="F28C6A", hlink="FFB547", folHlink="A9C4E4")
FONT = "Microsoft JhengHei"
KINSOKU = '<p:kinsoku lang="zh-TW" invalStChars="!),.:;?]}、。，．；：？！）］｝」』】" invalEndChars="([{（［｛「『【"/>'


def finalize(path):
    tmp = f"{path}.tmp"
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            if item.is_dir():                              # 資料夾項目會讓部分雲端服務打不開檔案
                continue
            data = src.read(item)
            if re.match(r"ppt/theme/theme\d+\.xml", item.filename):
                s = data.decode("utf8")
                scheme = "".join(f'<a:{k}><a:srgbClr val="{v}"/></a:{k}>' for k, v in COLORS.items())
                s, n = re.subn(r"<a:clrScheme.*?</a:clrScheme>", f'<a:clrScheme name="Blueprint">{scheme}</a:clrScheme>', s, flags=re.S)
                assert n == 1
                s = re.sub(r'<a:ea typeface="[^"]*"', f'<a:ea typeface="{FONT}"', s)
                s = re.sub(r'<a:font script="Hant" typeface="[^"]*"', f'<a:font script="Hant" typeface="{FONT}"', s)
                data = s.encode("utf8")
            elif re.match(r"ppt/slides/slide\d+\.xml", item.filename):
                data = re.sub(rb'lang="en-US"( altLang="en-US")?', b'lang="zh-TW" altLang="en-US"', data)
                data = data.replace(b'<a:ea typeface="Cambria Math"', f'<a:ea typeface="{FONT}"'.encode())
            elif item.filename == "ppt/presentation.xml":
                data = data.replace(b"<p:defaultTextStyle", KINSOKU.encode() + b"<p:defaultTextStyle", 1)
            dst.writestr(item, data)
    os.replace(tmp, path)
