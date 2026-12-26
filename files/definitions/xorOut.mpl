(xorOut[N,i0,i1,a,b]) :=
!(>[c]
	(in[c,N])
	!(xorGate[i0,i1,a,b,c])
)