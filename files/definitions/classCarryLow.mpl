(classCarryLow[N,+,*,k,e,H,Y]) :=
(>[i,h]
	(in2[i,h,H])
	(>[]
		(in[i,N])
		(>[]
			(preorder[N,*,k,i])
			(>[]
				(lowerInClass[N,+,*,k,e,i])
				(in2[i,h,Y])
			)
		)
	)
)