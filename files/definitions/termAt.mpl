(termAt[*,i,W,A,t]) :=
!(>[a]
	(in2[i,a,A])
	(>[w]
		(in2[i,w,W])
		!(in3[a,w,t,*])
	)
)