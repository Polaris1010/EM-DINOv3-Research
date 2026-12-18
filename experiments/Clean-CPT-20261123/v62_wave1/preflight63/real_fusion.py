"""Load the original forward with the sole coordinate builder replaced."""
from alignment import *
import inspect,textwrap
src=textwrap.dedent(inspect.getsource(Integrated.forward))
assert '2**level' in src
src=src[:src.index('    coords=[]')]+'    coords=list(centers(self.cnn.encoder,skips))\n'+src[src.index('    # Avoid FP16'):]
scope=dict(globals())
exec(src,scope)
class RealGeometry(Integrated):
    forward=scope['forward']
