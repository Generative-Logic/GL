(fullAdder[i0,i1,a,b,c,x,y]) :=
!(>[t]
	(xorGate[i0,i1,a,b,t])
	(>[u]
		(andGate[i0,i1,a,b,u])
		(>[v]
			(andGate[i0,i1,t,c,v])
			!(&(xorGate[i0,i1,t,c,x])(orGate[i0,i1,u,v,y]))
		)
	)
)