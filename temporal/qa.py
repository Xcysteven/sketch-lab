"""Build the disposable browser test page in work/gru/browser."""
from pathlib import Path
import uuid
root=Path(__file__).resolve().parents[1]
here=root.parents[1]/'work/gru/browser'
here.mkdir(exist_ok=True,parents=True)
dist=root/'simulator/dist'
if not (here/'open').exists():
    (here/'open').symlink_to((dist/'open').resolve(),target_is_directory=True)
s=(dist/'index.html').read_text().replace('sketch-lab-personal-v1','qa-'+uuid.uuid4().hex)
(here/'index.html').write_text(s.replace('</script></body>',(root/'temporal/browser-check.js').read_text()+'</script></body>'))
