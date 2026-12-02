(prime[N,+,*,i1,i2,p]) :=
(&
	(preorder[N,+,i2,p])
	(>[d]
		(in[d,N])
		(>[]
			(preorder[N,*,d,p])
			!(&
				!(=[d,i1])
				!(=[d,p])
			)
		)
	)
)
