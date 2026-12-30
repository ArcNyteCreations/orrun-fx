import zlib,struct,numpy as np
def save(p,a):
    a=np.asarray(a,np.uint8); a=a[...,None] if a.ndim==2 else a; h,w,c=a.shape; raw=b''.join(b'\0'+a[y].tobytes() for y in range(h)); k=lambda t,d:struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    open(p,'wb').write(b'\x89PNG\r\n\x1a\n'+k(b'IHDR',struct.pack('>IIBBBBB',w,h,8,{1:0,3:2}[c],0,0,0))+k(b'IDAT',zlib.compress(raw,6))+k(b'IEND',b''))
