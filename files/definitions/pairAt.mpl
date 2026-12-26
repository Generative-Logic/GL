(pairAt[i0,i1,j,A,B,x,z]) :=
!(>[a]
	(in2[j,a,A])
	(>[b]
		(in2[j,b,B])
		!(&(andGate[i0,i1,a,b,x])(xorGate[i0,i1,a,b,z]))
	)
)