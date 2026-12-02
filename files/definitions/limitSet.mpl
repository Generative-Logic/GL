(limitSet[N,+,M,n,L]) :=
(&
	(>[x]
		(in[x,L])
		(&
			(in[x,M])
			(preorder[N,+,x,n])
		)
	)
	(>[x]
		(&
			(in[x,M])
			(preorder[N,+,x,n])
		)
		(in[x,L])
	)
)