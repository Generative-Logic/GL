(zeroAbove[N,+,i0,d,n,S]) :=
(>[i]
	(strictOrder[N,+,d,i])
	(>[]
		(preorder[N,+,i,n])
		(in2[i,i0,S])
	)
)