(nontrivialFactor[N,+,*,i2,n,a]) :=
!(>[b]
	(in[b,N])
	!(&
		(in3[a,b,n,*])
		(&
			(preorder[N,+,i2,a])
			(&
				(strictOrder[N,+,a,n])
				(&
					(preorder[N,+,i2,b])
					(strictOrder[N,+,b,n])
				)
			)
		)
	)
)
