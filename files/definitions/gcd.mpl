(gcd[N,+,*,a,b,g]) :=
(&
	!(>[k](in[k,N])!(in3[g,k,a,*]))
	(&
		!(>[k](in[k,N])!(in3[g,k,b,*]))
		(>[d]
			(in[d,N])
			(>[]
				(preorder[N,*,d,a])
				(>[]
					(preorder[N,*,d,b])
					(preorder[N,+,d,g])
				)
			)
		)
	)
)