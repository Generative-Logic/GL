(linSol[N,+,*,c,a,b]) :=
!(>[x]
	(in[x,N])
	(>[y]
		(in[y,N])
		!(bezEq[N,+,*,c,a,x,b,y])
	)
)