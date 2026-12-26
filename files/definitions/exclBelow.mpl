(exclBelow[N,+,*,i0,k,H,Q]) :=
(>[i,h]
	(in2[i,h,H])
	(>[q]
		(in2[i,q,Q])
		(>[]
			(strictOrder[N,+,i,k])
			(in3[h,q,i0,*])
		)
	)
)