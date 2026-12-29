from pathlib import Path
import re
ROOT=Path('/content/workspace/agent2_w115_staged')
for p in sorted(ROOT.glob('*/view_*.xmp')):
 s=p.read_text(errors='ignore')
 has=re.search(r'<xcr:Position(?:\s[^>]*)?>(.*?)</xcr:Position>',s,re.S)
 attr=re.search(r'xcr:Position="([^"]+)"',s)
 if not has or not re.search(r'<xcr:Rotation(?:\s[^>]*)?>',s):
  ix=s.find('Position')
  print(p.parent.name,p.name,'element=',bool(has),'attribute=',bool(attr),'snippet=',repr(s[max(0,ix-120):ix+260]),flush=True)
