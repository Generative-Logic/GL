(adderEq[+,*,a,b,c,x,y,w]) :=
!(>[t]
	(in3[a,b,t,+])
	(>[l]
		(in3[t,c,l,+])
		!(mac[+,*,x,y,w,l])
	)
)