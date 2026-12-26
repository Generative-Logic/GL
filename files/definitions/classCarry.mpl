(classCarry[N,*,e,H,Y]) :=
(>[i,h]
	(in2[i,h,H])
	(>[]
		(in[i,N])
		(>[]
			(preorder[N,*,e,i])
			(in2[i,h,Y])
		)
	)
)