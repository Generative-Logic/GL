(pow2Seq[N,s,+,*,i0,i1,i2,n,W]) :=
(&
	(sequence[N,+,i0,n,W])
	(&
		(in2[i0,i1,W])
		(>[k,j]
			(in2[k,j,s])
			(>[x]
				(in2[k,x,W])
				(>[y]
					(in2[j,y,W])
					(in3[i2,x,y,*])
				)
			)
		)
	)
)