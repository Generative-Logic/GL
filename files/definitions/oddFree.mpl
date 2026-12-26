(oddFree[s,*,i2,m]) :=
(>[j,k]
	(in3[j,k,m,*])
	(>[i,t]
		(in3[i,i2,t,*])
		(>[]
			(in2[t,k,s])
			(=[j,m])
		)
	)
)