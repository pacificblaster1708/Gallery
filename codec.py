"""Reference wire formats. Dimensions are fixed by the negotiated protocol.

Fields go least significant bit first. Frames have zero padding to the next
byte. Payload accounting distinguishes useful bits and the final padding.
This is a serialization oracle, separate from the resident tensor benchmarks.
"""
from __future__ import annotations
import numpy as np

def bits_for(alphabet):
    if int(alphabet)!=alphabet or alphabet<1:raise ValueError('alphabet')
    return (int(alphabet)-1).bit_length()

def pack(*fields):
    """Each argument is a (nonnegative integer array, fixed width) pair."""
    parts=[]
    for values,width in fields:
        x=np.asarray(values)
        if x.dtype.kind not in 'iub' or not 0<=width<=32:raise ValueError('integer width')
        if np.any(x<0) or np.any(x.astype(np.uint64)>=2**width):raise ValueError('field overflow')
        y=x.reshape(-1,1).astype(np.uint64)
        parts.append(((y>>np.arange(width,dtype=np.uint64))&1).astype(np.uint8).ravel())
    bits=np.concatenate(parts) if parts else np.array([],np.uint8)
    return np.packbits(bits,bitorder='little').tobytes(),len(bits)

def unpack(payload,*fields):
    """Each argument is (number of values, bits per value)."""
    expected=sum(n*w for n,w in fields)
    if len(payload)!=(expected+7)//8:raise ValueError('frame length')
    bits=np.unpackbits(np.frombuffer(payload,dtype=np.uint8),bitorder='little')
    if bits[expected:].any():raise ValueError('nonzero frame padding')
    result=[]
    i=0
    for n,w in fields:
        if n<0 or not 0<=w<=32:raise ValueError('field dimensions')
        x=bits[i:i+n*w].reshape(n,w)
        result.append((x.astype(np.int64)<<np.arange(w)).sum(1))
        i+=n*w
    return result

def export_table(ids,action,T):
    """Compile a causal permutation and its deadlines. The internal index 0 is omitted."""
    d=len(ids)
    if not np.array_equal(np.sort(ids),np.arange(d)):raise ValueError('one to one routing required')
    if action.shape!=(d,T+2):raise ValueError('table shape')
    values=action[:,1:]
    if (values<np.arange(1,T+2)).any() or (values>T+1).any():raise ValueError('noncausal action')
    return pack((ids,bits_for(d)),(values-1,bits_for(T+1)))

def load_table(payload,d,T):
    ids,lut=unpack(payload,(d,bits_for(d)),(d*(T+1),bits_for(T+1)))
    actions=np.pad(lut.reshape(d,T+1)+1,((0,0),(1,0)))
    export_table(ids,actions,T)
    return ids,actions

def route(events,ids,actions):
    """Process one tick at a time. A newly received event can be emitted immediately."""
    T=actions.shape[1]-2
    seen=None
    for i,frame in enumerate(events,1):
        if i>T:raise ValueError('too many ticks')
        x=np.asarray(frame,dtype=bool)[:,ids]
        if seen is None:
            seen=np.zeros_like(x)
            due=np.full(x.shape,T+1,dtype=np.int32)
        if seen.shape!=x.shape:raise ValueError('batch shape changed')
        due=np.where(x&~seen,actions[:,i],due)
        seen|=x
        yield due==i

def order_words(stream,pairs):
    """Aggregate 2*win+tie counts in one pass. No timestamps or output probabilities."""
    a,b=np.asarray(pairs)
    seen=None
    for frame in stream:
        x=np.asarray(frame,dtype=bool)
        if seen is None:
            seen=np.zeros_like(x)
            sums=np.zeros(len(a),np.int64)
        active=~(seen[:,a]|seen[:,b])
        sums+=(2*(active&x[:,a]&~x[:,b])+(active&x[:,a]&x[:,b])).sum(0)
        seen|=x
    if seen is None:raise ValueError('empty stream')
    sums+=(~(seen[:,a]|seen[:,b])).sum(0)
    return sums

def counter_frame(spikes,pairs):
    n=len(spikes)
    words=order_words(spikes.swapaxes(0,1),pairs)
    width=bits_for(2*n+1)
    message,bits=pack((words,width))
    decoded,=unpack(message,(len(words),width))
    if np.any(decoded>2*n) or not np.array_equal(decoded,words):raise ValueError('invalid count')
    return message,bits,decoded/(2*n)

def request_word(T,lengths,choice,fixed=False):
    """Encode (start,length) for a request or None for abstention."""
    lengths=sorted(set(lengths))
    if not lengths or min(lengths)<1 or max(lengths)>T:raise ValueError('clock')
    if choice is None:
        if fixed:raise ValueError('a fixed request cannot abstain')
        return pack((0,1))
    start,length=choice
    if length not in lengths or not 0<=start<=T-length:raise ValueError('interval outside clock')
    if fixed:
        if len(lengths)!=1:raise ValueError('one fixed width')
        return pack((start,bits_for(T-length+1)))
    return pack((1,1),(start,bits_for(T)),(lengths.index(length),bits_for(len(lengths))))

def decode_request(payload,T,lengths,fixed=False):
    lengths=sorted(set(lengths))
    if fixed:
        if len(lengths)!=1:raise ValueError('one fixed width')
        span=lengths[0]
        start=unpack(payload,(1,bits_for(T-span+1)))[0].item()
    else:
        if payload==b'\x00':return None
        flag,x,i=unpack(payload,(1,1),(1,bits_for(T)),(1,bits_for(len(lengths))))
        if not flag.item() or i.item()>=len(lengths):raise ValueError('request code')
        start,span=x.item(),lengths[i.item()]
    if start+span>T or span<1:raise ValueError('illegal decoded interval')
    return start,span

def message(fine,precision,lengths,choice,fixed=False):
    """One buffered example. The receiver sees only the bit-packed preview and reply."""
    if not 1<=precision<=4:raise ValueError('precision')
    fine=np.asarray(fine)
    if fine.dtype.kind!='u' or np.any(fine>255) or fine.ndim!=2:raise ValueError('byte counts')
    fine=fine.astype(np.uint8,copy=False)
    T,C=fine.shape
    cap=(1<<precision)-1
    preview=np.minimum(fine,cap)
    data,pbits=pack((preview,precision))
    decoded,=unpack(data,(T*C,precision))
    received=decoded.reshape(T,C)
    req,rbit=request_word(T,lengths,choice,fixed)
    call=decode_request(req,T,lengths,fixed)
    if call!=choice:raise AssertionError('request round trip')
    reply=b''
    if call is not None:
        s,l=call
        source=fine[s:s+l]
        reply=(source if fixed else source[source>=cap]).tobytes()
        view=received[s:s+l]
        if fixed:view[:]=np.frombuffer(reply,np.uint8).reshape(l,C)
        else:view[view==cap]=np.frombuffer(reply,np.uint8)
    raw_bits=pbits+rbit+8*len(reply)
    return received,dict(useful_bits=raw_bits,framed_bytes=len(data)+len(req)+len(reply),
                         preview_bytes=len(data),reply_bytes=len(reply),request_bits=rbit)
