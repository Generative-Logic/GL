(exclClass[N,*,i0,e,X,Z]) :=
(>[i,x]
	(in2[i,x,X])
	(>[z]
		(in2[i,z,Z])
		(>[]
			(in[i,N])
			(>[]
				(preorder[N,*,e,i])
				(in3[x,z,i0,*])
			)
		)
	)
)