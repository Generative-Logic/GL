(zeroBetween[N,+,i0,n,b,c,T]) :=
(>[i]
	(preorder[N,+,b,i])
	(>[]
		(strictOrder[N,+,i,c])
		(>[]
			(preorder[N,+,i,n])
			(in2[i,i0,T])
		)
	)
)