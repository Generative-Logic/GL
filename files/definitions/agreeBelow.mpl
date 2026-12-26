(agreeBelow[N,+,k,X,Y]) :=
(>[i,x]
	(in2[i,x,X])
	(>[]
		(strictOrder[N,+,i,k])
		(in2[i,x,Y])
	)
)