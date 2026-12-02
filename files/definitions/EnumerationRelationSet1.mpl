(EnumerationRelationSet1[a,b,X]) :=
(&
	(>[x,y]
		(in2[x,y,X])
		(&
			(=[x,a])
			(=[y,b])
		)
	)
	(>[x,y]
		(&
			(=[x,a])
			(=[y,b])
		)
		(in2[x,y,X])
	)
)
