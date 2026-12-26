(EnumerationRelationSet3[a,b,c,d,e,f,X]) :=
(&
	(>[x,y]
		(in2[x,y,X])
		!(&(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d])))!(&(=[x,e])(=[y,f])))
	)
	(>[x,y]
		!(&(&!(&(=[x,a])(=[y,b]))!(&(=[x,c])(=[y,d])))!(&(=[x,e])(=[y,f])))
		(in2[x,y,X])
	)
)