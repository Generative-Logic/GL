(EnumerationRelationSet2[a,b,c,d,X]) :=
(&
	(>[x,y]
		(in2[x,y,X])
		!(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d])))
	)
	(>[x,y]
		!(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d])))
		(in2[x,y,X])
	)
)