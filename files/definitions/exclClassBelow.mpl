(exclClassBelow[N,+,*,i0,e,k,H,Q]) :=
(>[i,h]
	(in2[i,h,H])
	(>[q]
		(in2[i,q,Q])
		(>[]
			(preorder[N,*,e,i])
			(>[]
				(strictOrder[N,+,i,k])
				(in3[h,q,i0,*])
			)
		)
	)
)