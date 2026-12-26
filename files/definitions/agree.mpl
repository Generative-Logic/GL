(agree[N,+,k,A,B]) :=
(>[i]
	(preorder[N,+,i,k])
	(>[a]
		(in2[i,a,A])
		(in2[i,a,B])
	)
)