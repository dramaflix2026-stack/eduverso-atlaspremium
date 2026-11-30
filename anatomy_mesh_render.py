"""Non-generative medical mesh rendering. No image API calls."""
import hashlib
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import requests

BASE="https://raw.githubusercontent.com/Kevin-Mattheus-Moerman/BodyParts3D/2c83c698788cff57f6317bddcf712e7acfbea7d8/assets/BodyParts3D_data/stl/"
MESHES={
198:[(7211,"966ec7b6f67631cc16e8b756c0dac8e8b1beebf5",(218,157,135)),(7212,"a6f20ab26276b8d7c1881aa640bbaebd8d62e4d6",(218,157,135)),(18256,"f65d86172e3f9fa19484aacd73a0920a1f343fd3",(170,95,104)),(18257,"d0d5264022e41a3f2ebb4099d5606418b30649da",(170,95,104)),(19235,"434f0b7a68346ea2991764e6f7b40ccb478029b5",(244,197,155)),(19236,"5916517f2dff049a62515c3ef3ad8ccbbafcecb3",(244,197,155))],
259:[(50875,"ec27a27e5dca4c0962fe84d81717ecd0b35540f7",(242,192,107)),(50878,"f1241c1f68cfa79da59dcf62cb93bd22a760286d",(242,192,107)),(62045,"11bc026db3ddac362db64026bf73f0e4797c0081",(246,203,128)),(62382,"f4234aee56e271b30f416eba258836a2651d64a4",(222,154,94)),(67936,"9048f3c2d5eb4a8594da113cbb675f1086185632",(222,154,94)),(73303,"840da85b0851ae21ee474ace4da328c906f9f010",(166,123,213)),(73304,"a8ecc3e364e3f26ea12bde76f9a648d5703ad7b0",(166,123,213))]
}
SOURCE="https://github.com/Kevin-Mattheus-Moerman/BodyParts3D/tree/2c83c698788cff57f6317bddcf712e7acfbea7d8"
AUTHOR="BodyParts3D, © The Database Center for Life Science (DBCLS)"
LICENSE="CC BY-SA 2.1 Japan — https://creativecommons.org/licenses/by-sa/2.1/jp/"
def metadata():
    return {"source":SOURCE,"author":AUTHOR,"license":LICENSE,"modifications":"Seleção das estruturas, câmera, materiais ilustrativos, iluminação, fundo violeta e renderização 2D. Distribuir a prancha derivada sob a mesma licença."}
def read_stl(raw):
    if len(raw)<84:
        raise ValueError("STL incompleto")
    n=struct.unpack_from("<I",raw,80)[0]
    if n<1 or n>350000 or len(raw)!=84+50*n:
        raise ValueError("STL binário inválido ou excede limite")
    dt=np.dtype([("normal","<f4",(3,)),("verts","<f4",(3,3)),("attr","<u2")])
    triangles=np.frombuffer(raw,dtype=dt,offset=84,count=n)["verts"].astype(np.float64)
    if not np.isfinite(triangles).all():
        raise ValueError("Coordenadas inválidas")
    return triangles
def get_mesh(cache, fma, expected):
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/("FMA%d-%s.stl"%(fma,expected[:10]))
    if path.is_file():
        raw=path.read_bytes()
    else:
        with requests.get(BASE+"FMA%d.stl"%fma,timeout=(8,40),stream=True,allow_redirects=False) as r:
            r.raise_for_status()
            if r.status_code!=200:
                raise ValueError("Download de malha indisponível")
            raw=bytearray()
            for chunk in r.iter_content(65536):
                raw.extend(chunk)
                if len(raw)>20*1024*1024:
                    raise ValueError("Malha excede limite")
            raw=bytes(raw)
    digest=hashlib.sha1(("blob %d\0"%len(raw)).encode()+raw).hexdigest()
    if digest!=expected:
        raise ValueError("Integridade da malha não confirmada")
    if not path.is_file():
        path.write_bytes(raw)
    return read_stl(raw)
def render_meshes(parts, image_id, angle=0):
    # Orthographic projection preserves relative anatomical positions and scale.
    # BodyParts3D uses X lateral, Y anteroposterior and Z superior/inferior.
    if image_id==259:
        right=np.array([1.,0.,0.]); up=np.array([0.,-1.,0.]); front=np.array([0.,0.,-1.])
    elif image_id==184:
        # Uploaded teaching mesh: use its documented front (XY, positive Z).
        right=np.array([1.,0.,0.]); up=np.array([0.,1.,0.]); front=np.array([0.,0.,1.])
    else:
        right=np.array([1.,0.,0.]); up=np.array([0.,0.,1.]); front=np.array([0.,-1.,0.])
    a=np.deg2rad(angle)
    right,front=right*np.cos(a)-front*np.sin(a),front*np.cos(a)+right*np.sin(a)
    cam=np.stack([right,up,front],axis=1)
    tris=np.concatenate([p[0]@cam for p in parts])
    colors=np.concatenate([np.tile(np.array(p[1],dtype=float),(len(p[0]),1)) for p in parts])
    if len(tris)>350000:
        raise ValueError("Conjunto de malhas muito grande")
    low=tris.reshape(-1,3).min(axis=0); high=tris.reshape(-1,3).max(axis=0)
    extent=max(high[0]-low[0],high[1]-low[1])
    if extent<=1e-9:
        raise ValueError("Malha sem extensão visível")
    size=1440
    center=(low+high)/2
    xy=(tris[:,:,:2]-center[:2])*(size*.80/extent)
    xy[:,:,0]+=size/2
    xy[:,:,1]=size/2-xy[:,:,1]
    normals=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    lengths=np.linalg.norm(normals,axis=1)
    normals/=np.maximum(lengths[:,None],1e-12)
    # Two-sided soft lighting for STL surfaces, with subtle violet rim.
    normals=np.where(normals[:,2,None]<0,-normals,normals)
    key=np.array([-.45,.58,.68]);key/=np.linalg.norm(key)
    fill=np.array([.68,.25,.58]);fill/=np.linalg.norm(fill)
    light=.48+.42*np.maximum(normals@key,0)+.16*np.maximum(normals@fill,0)
    spec=np.maximum(normals@np.array([-.25,.30,.92]),0)**18
    rgb=np.clip(colors*light[:,None]+spec[:,None]*36+(1-np.abs(normals[:,2,None]))*np.array([13,6,26]),0,255).astype(np.uint8)
    yy,xx=np.ogrid[:size,:size]
    glow=np.clip(1-(((xx-size*.45)/(size*.75))**2+((yy-size*.38)/(size*.85))**2)**.5,0,1)
    bg=np.empty((size,size,3),dtype=np.uint8)
    for c,(base,extra) in enumerate([(19,39),(8,18),(34,46)]):
        bg[:,:,c]=base+glow*extra
    canvas=Image.fromarray(bg,"RGB")
    draw=ImageDraw.Draw(canvas)
    # Draw in depth order. This lightweight CPU renderer is not a diagnostic tool.
    order=np.argsort(tris[:,:,2].mean(axis=1))
    for idx in order:
        if lengths[idx]>1e-12:
            draw.polygon([tuple(v) for v in xy[idx]],fill=tuple(int(v) for v in rgb[idx]))
    return canvas.resize((1024,1024),Image.Resampling.LANCZOS)
def render_scene(image_id, cache, angle=0):
    if image_id not in MESHES:
        raise ValueError("Sem malha de referência cadastrada para esta cena")
    return render_meshes([(get_mesh(cache,fma,sha),color) for fma,sha,color in MESHES[image_id]],image_id,angle)
