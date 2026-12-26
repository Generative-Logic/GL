(sumCell[i0,i1,s,i,A,B,C,x]) :=
!(>[a]
	(in2[i,a,A])
	(>[b]
		(in2[i,b,B])
		(>[c]
			(in2[i,c,C])
			(>[j]
				(in2[i,j,s])
				(>[y]
					(in2[j,y,C])
					!(fullAdder[i0,i1,a,b,c,x,y])
				)
			)
		)
	)
)