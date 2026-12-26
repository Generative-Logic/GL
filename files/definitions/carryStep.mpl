(carryStep[+,*,k,X,Z,Y]) :=
(>[i,x]
	(in2[i,x,X])
	(>[z]
		(in2[i,z,Z])
		(>[j]
			(in3[j,k,i,+])
			(>[d]
				(in2[j,d,Y])
				(>[y]
					(in2[i,y,Y])
					(mac[+,*,x,z,d,y])
				)
			)
		)
	)
)