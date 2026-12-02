(minimum[N,+,M,m]) :=
(&
	(in[m,M])
	(>[x]
		(in[x,M])
		(preorder[N,+,m,x])
	)
)
