(muxCell[i0,i1,i,q,A,B,c]) :=
!(>[a]
	(in2[i,a,A])
	(>[b]
		(in2[i,b,B])
		!(muxGate[i0,i1,q,a,b,c])
	)
)