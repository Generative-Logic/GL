(sumBit[i0,i1,a,b,c,t]) :=
!(>[p]
	(xorGate[i0,i1,a,b,p])
	!(xorGate[i0,i1,p,c,t])
)