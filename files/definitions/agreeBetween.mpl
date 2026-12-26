(agreeBetween[N,+,k,c,X,Y]) :=
(>[i,x]
	(in2[i,x,X])
	(>[]
		(in[i,N])
		(>[]
			(preorder[N,+,k,i])
			(>[]
				(strictOrder[N,+,i,c])
				(in2[i,x,Y])
			)
		)
	)
)