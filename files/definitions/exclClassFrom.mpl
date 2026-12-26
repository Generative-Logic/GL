(exclClassFrom[N,+,*,i0,e,k,H,Q]) :=
(>[i,h]
	(in2[i,h,H])
	(>[q]
		(in2[i,q,Q])
		(>[]
			(in[i,N])
			(>[]
				(preorder[N,*,e,i])
				(>[]
					(preorder[N,+,k,i])
					(in3[h,q,i0,*])
				)
			)
		)
	)
)